"""Score the Phase 3 tool requests and time same-state KV reuse using actual native inference."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.system_one_native import encode_batch, run_native

TOOLS = {"get_runtime_metrics": "Read live CPU, queue, and worker counters",
         "list_recent_diagnostics": "List saved diagnostic runs and historical records",
         "search_runbook": "Look up written maintenance procedures and troubleshooting guides"}
ROUTE = {"type":"choice","instructions":"Which tool best addresses the operator request?","criteria":TOOLS}
TEMP = 1.0


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def invoke(tok, runner, weights, state, questions, mode, reuse):
    payload, prefix_tokens = encode_batch(tok,state,questions,mode,TEMP,reuse)
    started = time.perf_counter()
    result = run_native(runner,weights,payload,timeout=300)
    result["process_wall_ms"] = 1000*(time.perf_counter()-started)
    result["shared_prefix_tokens"] = prefix_tokens
    if len(result["answers"])!=len(questions):
        raise ValueError("Native answer count mismatch")
    for answer in result["answers"]:
        p=answer["probabilities"]
        if not all(math.isfinite(x) and 0<=x<=1 for x in p) or abs(sum(p)-1)>1e-8:
            raise ValueError("Invalid native probabilities")
        if answer["winner"]!=max(range(len(p)),key=p.__getitem__):
            raise ValueError("Inconsistent winning label")
    return result


def metrics(rows):
    n=len(rows)
    correct=sum(r["correct"] for r in rows)
    summary={"n":n,"correct":correct,"accuracy":correct/n,
             "mean_latency_ms":statistics.mean(r["latency_ms"] for r in rows),
             "predictions":dict(Counter(r["prediction"] or "invalid" for r in rows)),
             "ece_10_bins":None,"multiclass_brier":None}
    if all(r.get("probabilities") is not None for r in rows):
        bins=[[] for _ in range(10)]
        for r in rows:
            conf=max(r["probabilities"])
            bins[min(9,int(conf*10))].append((conf,float(r["correct"])))
        summary["ece_10_bins"]=sum(abs(sum(conf-right for conf,right in b))/n for b in bins)
        summary["multiclass_brier"]=statistics.mean(
            sum((p-int(tool==r["expected"]))**2 for p,tool in zip(r["probabilities"],TOOLS)) for r in rows)
        summary["confidence_bin_counts"]=[len(b) for b in bins]
    return summary


def measure_prefix(tok,runner,weights):
    state="\n".join(f"Relay R7 reading {i}: queue depth 3, task state active, temperature 48 C."
                    for i in range(12))
    questions={"route":ROUTE,"severity":{"type":"score","instructions":"Rate the incident severity.",
               "criteria":["Normal","Needs scheduled checks","Urgent inspection"]},
               "alarm":{"type":"noul","instructions":"Is an immediate outage reported?"}}
    pairs=[]
    for i in range(3):
        pair={}
        for reuse in ((False,True) if i%2==0 else (True,False)):
            pair["reuse" if reuse else "no_reuse"]=invoke(tok,runner,weights,state,questions,"raw",reuse)
        off,on=pair["no_reuse"],pair["reuse"]
        delta=max(abs(p-q) for a,b in zip(off["answers"],on["answers"])
                  for p,q in zip(a["probabilities"],b["probabilities"],strict=True))
        if (delta>1e-8 or off["prefix_steps"]!=3*on["prefix_steps"] or
            on["prefix_steps"]!=on["shared_prefix_tokens"] or off["question_tokens"]!=on["question_tokens"]):
            raise ValueError("KV reuse changed predictions or token accounting")
        pair["max_probability_delta"]=delta
        pairs.append(pair)
    a,b=(statistics.median(p[k]["latency_ms"] for p in pairs) for k in ("no_reuse","reuse"))
    return {"weights":"q4","state":state,"questions":questions,"trials":pairs,
            "median_no_reuse_ms":a,"median_reuse_ms":b,"speedup":a/b}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runner",required=True,type=Path)
    cli.add_argument("--tokenizer",required=True,type=Path,help="Path to local tokenizer.json")
    cli.add_argument("--output",type=Path,default=ROOT/"artifacts/system_one_eval.json")
    args=cli.parse_args()
    runner=args.runner.resolve()
    rev=subprocess.check_output([runner,"build-info"],text=True).strip()
    subprocess.run(["git","merge-base","--is-ancestor",rev,"HEAD"],cwd=ROOT,check=True)
    subprocess.run(["git","diff","--quiet",rev,"--","engine","CMakeLists.txt"],cwd=ROOT,check=True)
    tok=Tokenizer.from_file(str(args.tokenizer))
    base_path=ROOT/"artifacts/fsm_eval.json"
    base=json.loads(base_path.read_text("utf-8"))
    ref=json.loads((ROOT/"artifacts/hf_reference.json").read_text("utf-8"))
    if sha(args.tokenizer)!=base["tokenizer_json_sha256"]:
        raise ValueError("Historical tokenizer hash mismatch")
    cases=base["cases"]
    if len({c["request"] for c in cases})!=30 or Counter(c["expected_tool"] for c in cases)!=dict.fromkeys(TOOLS,10):
        raise ValueError("Expected 30 unique balanced requests")
    weights={k: ROOT/f"weights/smollm2-{k}.ebm" for k in ("fp32","q4")}
    for path in weights.values():
        export=next(x for x in ref["exports"] if ROOT/x["path"]==path)
        with path.open("rb") as f:
            header=f.read(256)
            if header[60:124].decode()!=export["sha256_payload"] or hashlib.file_digest(f,"sha256").hexdigest()!=export["sha256_payload"]:
                raise ValueError("Checkpoint export differs")
    if (ROOT/base["weights_file"]).resolve()!=weights["fp32"].resolve():
        raise ValueError("Wrong baseline weights")
    arms={}
    for old,key in (("bare","bare"),("fsm","json_fsm")):
        rows=[]
        for c in cases:
            r=c["runs"][old]
            rows.append({"id":c["id"],"expected":c["expected_tool"],"prediction":r["selected_tool"],
                         "correct":r["tool_correct"],"latency_ms":r["prefill_ms"]+r["decode_ms"]})
        arms[key]={"source":"artifacts/fsm_eval.json","summary":metrics(rows),"cases":rows}
    for precision,mode in (("fp32","raw"),("fp32","null_cal"),("fp32","cyclic"),("q4","raw")):
        key="system_one_"+mode+("_q4" if precision=="q4" else "")
        print("Measuring "+key,flush=True)
        rows=[]
        for c in cases:
            result=invoke(tok,runner,weights[precision],c["request"],{"route":ROUTE},mode,True)
            if result["git_commit"]!=rev: raise ValueError("Runner changed during evaluation")
            answer,=result["answers"]
            prediction=list(TOOLS)[answer["winner"]]
            rows.append({"id":c["id"],"request":c["request"],"expected":c["expected_tool"],"prediction":prediction,
                         "correct":c["expected_tool"]==prediction,"probabilities":answer["probabilities"],
                         **{k:result[k] for k in ("latency_ms","process_wall_ms","prefix_steps","question_tokens")}})
        arms[key]={"weights":precision,"calibration":mode,"summary":metrics(rows),"cases":rows}
        print(json.dumps(arms[key]["summary"]),flush=True)
    print("Measuring matched three-question reuse",flush=True)
    kv=measure_prefix(tok,runner,weights["q4"])
    report={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"git_commit":rev,
            "runner_sha256":sha(runner),"host_cpu_model":os.environ["EB_CPU_MODEL"],
            "checkpoint_revision":ref["revision"],"tokenizer_sha256":sha(args.tokenizer),
            "weights_sha256":{k:sha(v) for k,v in weights.items()},
            "benchmark_sha256":sha(__file__),"encoder_sha256":sha(ROOT/"backend/system_one_native.py"),
            "baseline_sha256":sha(base_path),"baseline_git_commit":base["git_commit"],
            "decision_kv":"fp16","baseline_kv":"fp32","threads":4,"temperature":TEMP,
            "temperature_fit":False,"tools_in_probability_order":list(TOOLS),"question":ROUTE,
            "baseline_calibration_note":"No candidate-level probabilities were recorded for historical generations.",
            "latency_definition":"In-engine elapsed per request, excluding weight loading; historical baseline is prefill_ms+decode_ms. System One also records process wall clock per call.",
            "arms":arms,"prefix_reuse":kv}
    tmp=args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    tmp.replace(args.output)
    print("KV speedup",kv["speedup"],flush=True)

if __name__=="__main__":
    main()

