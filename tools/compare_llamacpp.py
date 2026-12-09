"""Run equal CPU decode workloads against the real llama-bench executable."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess

TOKENS=128
REPEATS=3

def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def main():
    p=argparse.ArgumentParser()
    for name in ("runner","ebm","llama-bench","gguf","release","checkpoint","output"):
        p.add_argument(f"--{name}",required=True,type=Path)
    args=p.parse_args()
    exe=args.runner.resolve()
    revision,compiler,flags=subprocess.check_output([exe,"build-info"],text=True).splitlines()
    edge=[str(exe),"bench-decode",str(args.ebm),str(TOKENS),str(REPEATS)]
    other=[str(args.llama_bench.resolve()),"-m",str(args.gguf),"-p","0","-n",str(TOKENS),
           "-t","4","-ngl","0","-ctk","f16","-ctv","f16","-fa","off","-r",str(REPEATS),"-o","json"]
    rates=json.loads(subprocess.check_output(edge,text=True,timeout=180))
    proc=subprocess.run(other,capture_output=True,text=True,timeout=180)
    if proc.returncode:
        raise RuntimeError(proc.stderr or proc.stdout)
    raw=json.loads(proc.stdout)
    if len(raw)!=1:
        raise RuntimeError("Expected exactly one llama-bench decode result")
    row=raw[0]
    if (row["n_threads"],row["n_prompt"],row["n_gen"],row["type_k"],row["type_v"],row["n_gpu_layers"])!=(4,0,TOKENS,"f16","f16",0):
        raise RuntimeError(f"llama-bench settings did not match: {row}")
    theirs=row["samples_ts"]
    if any(len(data)!=REPEATS or any(not math.isfinite(x) or x<=0 for x in data) for data in (rates,theirs)):
        raise RuntimeError("Incomplete or invalid throughput samples")
    final={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"host_cpu_model":os.environ["EB_CPU_MODEL"],
           "git_commit":revision,"compiler_or_runtime_version":compiler,"build_flags":flags,
           "llama_release":json.loads(args.release.read_text(encoding="utf-8-sig")),"llama_build_commit":row["build_commit"],
           "same_checkpoint_directory":str(args.checkpoint),"checkpoint_safetensors_sha256":file_hash(args.checkpoint/"model.safetensors"),
           "gguf_sha256":file_hash(args.gguf),"gguf_bytes":args.gguf.stat().st_size,
           "edge_ebm_sha256":file_hash(args.ebm),"kv_precision":"fp16","threads":4,"decode_tokens":TOKENS,"repetitions":REPEATS,
           "edge":{"command":edge,"tokens_per_second_samples":rates,"median_tps":statistics.median(rates)},
           "llama_cpp":{"command":other,"tokens_per_second_samples":theirs,"median_tps":statistics.median(theirs),
                        "raw":row,"stderr":proc.stderr}}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    tmp=args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(final,indent=2)+"\n",encoding="utf-8")
    tmp.replace(args.output)
    print(json.dumps({"edge_median_tps":final["edge"]["median_tps"],"llama_median_tps":final["llama_cpp"]["median_tps"],
                      "llama_build_commit":row["build_commit"]}))

if __name__=="__main__":
    main()
