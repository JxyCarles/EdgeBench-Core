"""Run paired field-order and one-shot ablations on the Phase 3 questions."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import tempfile

from bench_fsm_eval import QUESTIONS, SCHEMA_PATH, schema_decode, sha, tokenizer_vocab
from transformers import AutoTokenizer

SYSTEM = (
    "Select one read-only tool. get_runtime_metrics reads live service counters. "
    "list_recent_diagnostics lists previously saved reports. search_runbook searches written guidance. "
    "Return exactly one JSON object with fields for the chosen tool, a short English reason "
    "(1 to 72 characters), and numeric confidence from 0 to 1. No extra text."
)
EXAMPLE = [
    {"role":"user","content":"The operator wants to consult the handbook about replacing a fan filter."},
    {"role":"assistant","content":'{"reason":"The handbook contains maintenance instructions","tool":"search_runbook","confidence":0.9}'},
]
ARMS = ("bare","fsm_tool_first","fsm_reason_first","fsm_reason_first_1shot")


def summarize(cases, arm):
    runs=[c["runs"][arm] for c in cases]
    samples=sorted(t for r in runs for t in r["mask_us"])
    return {
        "cases":len(runs),
        **{k:sum(r[k] for r in runs) for k in ("json_parseable","schema_valid","tool_correct")},
        "predictions":dict(Counter(r["selected_tool"] or "invalid" for r in runs)),
        "correct_by_expected_tool":{tool:sum(c["runs"][arm]["tool_correct"] for c in cases
                                              if c["expected_tool"]==tool) for tool in QUESTIONS},
        "mask_us":{"count":len(samples),"p50":statistics.median(samples) if samples else None,
                   "p95":samples[math.ceil(.95*len(samples))-1] if samples else None},
    }


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("runner","weights","tokenizer","output"):
        cli.add_argument("--"+key,type=Path,required=True)
    args=cli.parse_args()
    runner=args.runner.resolve()
    root=Path(__file__).resolve().parents[1]
    revision,compiler,flags=subprocess.check_output([runner,"build-info"],text=True).splitlines()
    if revision!=subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip():
        raise RuntimeError("Rebuild runner at the experiment source revision")
    subprocess.run(["git","diff","--quiet","HEAD","--","engine","tools","CMakeLists.txt"],cwd=root,check=True)
    tok=AutoTokenizer.from_pretrained(args.tokenizer,local_files_only=True)
    cases=[dict(id=3*i+j+1,request=questions[i],expected_tool=tool,runs={})
           for i in range(10) for j,(tool,questions) in enumerate(QUESTIONS.items())]
    setup={}
    with tempfile.TemporaryDirectory() as tmp:
        vocab=Path(tmp)/"vocab.ebv"
        path=Path(tmp)/"prompts.txt"
        pieces=tokenizer_vocab(tok,vocab)
        vocab_sha=sha(vocab)
        for arm in ARMS[1:]:
            order="tool_first" if arm=="fsm_tool_first" else "reason_first"
            paired=arm=="fsm_tool_first"
            ids=[]
            for case in cases:
                messages=[{"role":"system","content":SYSTEM}]
                if arm.endswith("1shot"): messages+=EXAMPLE
                messages.append({"role":"user","content":case["request"]})
                ids.append(tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True))
            path.write_text("".join(" ".join(map(str,p))+"\n" for p in ids),encoding="ascii")
            cmd=[runner,"batch",args.weights,vocab,path,str(tok.eos_token_id),"--schema-order",order]
            if not paired: cmd.append("--fsm-only")
            print("Measuring "+arm+(" and bare" if paired else ""),flush=True)
            proc=subprocess.run(cmd,text=True,capture_output=True,timeout=1200)
            if proc.returncode: raise RuntimeError(proc.stderr)
            head,*records=map(json.loads,proc.stdout.splitlines())
            setup[arm]=head
            count=2 if paired else 1
            if len(records)!=count*len(cases): raise RuntimeError("Incomplete native batch")
            for i,case in enumerate(cases):
                prompt_key="one_shot_prompt_ids" if arm.endswith("1shot") else "zero_shot_prompt_ids"
                if case.setdefault(prompt_key,ids[i])!=ids[i]: raise RuntimeError("Unpaired prompt")
                for run in records[count*i:count*(i+1)]:
                    mode=run["mode"]
                    if mode not in (("bare","fsm") if paired else ("fsm",)): raise RuntimeError("Unexpected mode")
                    key=arm if mode=="fsm" else "bare"
                    if key in case["runs"]: raise RuntimeError("Duplicate run")
                    output=tok.decode(run["token_ids"],skip_special_tokens=True,clean_up_tokenization_spaces=False)
                    parsed,valid,selected=schema_decode(output)
                    if mode=="fsm":
                        if output!="".join(pieces[t] for t in run["token_ids"]): raise RuntimeError("Byte drift")
                        expected_keys=["tool","reason","confidence"] if paired else ["reason","tool","confidence"]
                        valid=valid and run["stop"]=="schema" and list(json.loads(output))==expected_keys
                        if len(run["mask_us"])!=len(run["token_ids"]): raise RuntimeError("Missing mask samples")
                    if not valid: selected=None
                    case["runs"][key]={**run,"text":output,"json_parseable":parsed,"schema_valid":valid,
                                       "selected_tool":selected,"tool_correct":valid and selected==case["expected_tool"]}
    report=dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),git_commit=revision,
                host_cpu_model=os.environ["EB_CPU_MODEL"],compiler_or_runtime_version=compiler,build_flags=flags,
                threads=4,kv_precision="fp32",weights_sha256=sha(args.weights),weights_file=str(args.weights),
                tokenizer_sha256=sha(args.tokenizer/"tokenizer.json"),ascii_vocab_sha256=vocab_sha,
                schema_sha256=sha(SCHEMA_PATH),system_prompt=SYSTEM,one_shot_messages=EXAMPLE,
                setup=setup,case_count=len(cases),summary={arm:summarize(cases,arm) for arm in ARMS},cases=cases)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    tmp=args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    tmp.replace(args.output)
    print(json.dumps(report["summary"]))
    if any(report["summary"][arm]["schema_valid"]!=len(cases) for arm in ARMS[1:]):
        raise SystemExit("Constrained schema gate failed")


if __name__=="__main__":
    main()

