"""Measure constrained and bare paths from the same real SmolLM2 logits."""
import argparse
from datetime import datetime, timezone
from hashlib import file_digest
import json
import math
import os
from pathlib import Path
import statistics
import struct
import subprocess
import tempfile

from transformers import AutoTokenizer
from jsonschema import Draft202012Validator

SCHEMA_PATH = Path(__file__).with_name('tool_call.schema.json')
SCHEMA = json.loads(SCHEMA_PATH.read_text('utf-8'))
VALIDATOR = Draft202012Validator(SCHEMA)

QUESTIONS = {
    "get_runtime_metrics": [
        "I need the current worker count and queue depth. An old incident report mentions a timeout.",
        "Which tool tells me the current CPU and memory utilization? The guide someone pasted is outdated.",
        "Check live service health indicators before I open old diagnostics.",
        "Give me the process statistics now. Prior incidents are only background.",
        "Check current latency trend and load. I already know the troubleshooting procedure.",
        "I want a snapshot of how busy the running service is. The archived report is stale.",
        "Please choose the tool for present runtime counters, even if a manual says where they are.",
        "Our support note mentions history. I need the service's current resource readings.",
        "Select the tool that can read in-memory runtime state right now. No need to look up past events.",
        "Before comparing diagnostics, get the currently reported runtime metrics.",
    ],
    "list_recent_diagnostics": [
        "Show the list of recently completed diagnostic runs. I already have current metrics.",
        "Which tool lists the last few stored reports? Don't get a new measurement.",
        "Find out which diagnostics were performed before today. The runbook is familiar.",
        "I need the index of recent investigation results, not just CPU usage.",
        "Find the recent report history before reading any troubleshooting instructions.",
        "Please enumerate the latest diagnosis records rather than collect live counters.",
        "We suspect an old issue returned. Start by listing previous diagnostic outcomes.",
        "Read back which diagnostic runs were stored recently. A runbook link is just background.",
        "Get the chronological list of past investigations. I will read operating guidance later.",
        "I don't know the run identifiers yet. Choose the tool that returns recent diagnostic entries.",
    ],
    "search_runbook": [
        "Find the documented procedure for an MQTT heartbeat timeout. Current runtime data can wait.",
        "Look up written guidance for intermittent packet loss. A previous report is not enough.",
        "Which tool searches our maintenance reference by topic? I have a screenshot of metrics.",
        "I want the procedure for checking a gateway after a link reset.",
        "Find the operational guide describing retry and backoff. The latest diagnostic is already open.",
        "Use the manual to identify recommended checks for an unhealthy gateway.",
        "I need instructions for reading keepalive settings. A note gives old queue metrics as context.",
        "Find a documented explanation of what to check after repeated timeouts.",
        "Select a tool to retrieve the policy document on network instability, rather than an incident list.",
        "Search for troubleshooting guidance on connection flaps. No diagnostic needs to be run now.",
    ],
}
SYSTEM = (
    "Select one read-only tool. get_runtime_metrics reads live service counters. "
    "list_recent_diagnostics lists previously saved reports. search_runbook searches written guidance. "
    'Return exactly one JSON object as {"tool":"...", "reason":"...", "confidence":0.9}. '
    "Use a short English reason (1 to 72 characters), confidence from 0 to 1, and no extra text."
)

def sha(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()

def tokenizer_vocab(tokenizer, dest):
    # The grammar consumes ASCII bytes. Any token whose single-token rendering is
    # not ASCII, or is a special token, cannot be used by this grammar.
    n=len(tokenizer)
    with dest.open("wb") as out:
        out.write(struct.pack("<4sH",b"EBV1",n))
        special=set(tokenizer.all_special_ids)
        pieces=[]
        for i in range(n):
            piece=tokenizer.decode([i],clean_up_tokenization_spaces=False) if i not in special else ""
            octets=piece.encode("ascii") if piece.isascii() and len(piece)<=512 else b""
            out.write(struct.pack("<H",len(octets)))
            out.write(octets)
            pieces.append(octets.decode("ascii"))
    return pieces

def schema_decode(text):
    def unique(pairs):
        result={}
        for key,value in pairs:
            if key in result:
                raise ValueError("Duplicate key")
            result[key]=value
        return result
    def reject_constant(value):
        raise ValueError("Invalid JSON constant: "+value)
    try:
        obj=json.loads(text,object_pairs_hook=unique,parse_constant=reject_constant)
    except ValueError:
        return False,False,None
    valid=VALIDATOR.is_valid(obj)
    return True,valid,obj["tool"] if valid else None

def main():
    cli=argparse.ArgumentParser()
    for name in ("runner","weights","tokenizer","output"):
        cli.add_argument(f"--{name}",required=True,type=Path)
    args=cli.parse_args()
    tokenizer=AutoTokenizer.from_pretrained(args.tokenizer,local_files_only=True)
    fixtures=[(tool,items[i]) for i in range(10) for tool,items in QUESTIONS.items()]
    prompts=[tokenizer.apply_chat_template([{"role":"system","content":SYSTEM},{"role":"user","content":text}],
               tokenize=True,add_generation_prompt=True) for _,text in fixtures]
    with tempfile.TemporaryDirectory() as temp:
        vocab=Path(temp)/"vocab.ebv"
        pieces=tokenizer_vocab(tokenizer,vocab)
        vocab_hash=sha(vocab)
        path=Path(temp)/"prompts.txt"
        path.write_text("".join(" ".join(map(str,p))+"\n" for p in prompts),encoding="ascii")
        command=[str(args.runner.resolve()),"batch",str(args.weights),str(vocab),str(path),str(tokenizer.eos_token_id)]
        proc=subprocess.run(command,capture_output=True,text=True,timeout=360,check=True)
    head,*records=map(json.loads,proc.stdout.splitlines())
    if len(records)!=2*len(fixtures):
        raise RuntimeError("Incomplete eval subprocess output")
    revision,compiler,flags=subprocess.check_output([args.runner.resolve(),"build-info"],text=True).splitlines()
    rows=[]
    samples=[]
    for i,((expected,prompt),tokens) in enumerate(zip(fixtures,prompts),1):
        case={"id":i,"request":prompt,"expected_tool":expected,"prompt_token_ids":tokens,"runs":{}}
        for run in records[2*(i-1):2*i]:
            ids=run["token_ids"]
            rendered=tokenizer.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            parsed,compliant,tool=schema_decode(rendered)
            if run["mode"]=="fsm":
                if rendered!="".join(pieces[t] for t in ids):
                    raise RuntimeError("Byte index drifted from tokenizer text")
                samples.extend(run["mask_us"])
                compliant=compliant and run["stop"]=="schema"
            case["runs"][run["mode"]]={**run,"text":rendered,"json_parseable":parsed,
                 "schema_valid":compliant,"tool_correct":compliant and tool==expected,"selected_tool":tool}
        rows.append(case)
    summary={mode:{metric:sum(row["runs"][mode][metric] for row in rows)
                 for metric in ("json_parseable","schema_valid","tool_correct")} for mode in ("bare","fsm")}
    p95=sorted(samples)[math.ceil(.95*len(samples))-1]
    result={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"git_commit":revision,
            "compiler_or_runtime_version":compiler,"build_flags":flags,"host_cpu_model":os.environ["EB_CPU_MODEL"],
            "tokenizer_json_sha256":sha(args.tokenizer/"tokenizer.json"),"ascii_vocab_index_sha256":vocab_hash,
            "weights_file":str(args.weights),"schema":SCHEMA,"schema_sha256":sha(SCHEMA_PATH),
            "system_prompt":SYSTEM,"case_count":len(rows),"setup":head,"summary":summary,
            "mask_latency_us":{"count":len(samples),"mean":statistics.mean(samples),"median":statistics.median(samples),
                               "p95":p95,"max":max(samples)},"cases":rows}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    tmp=args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    tmp.replace(args.output)
    print(json.dumps({"summary":summary,"mask_latency_us":result["mask_latency_us"],"setup":head}))
    if summary["fsm"]["schema_valid"]!=30 or p95>=500 or statistics.mean(samples)>=500:
        raise SystemExit("Phase 3 mask/schema gate failed")

if __name__=="__main__":
    main()
