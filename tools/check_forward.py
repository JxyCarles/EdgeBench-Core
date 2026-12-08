"""Compare generated C++ token IDs against the saved PyTorch references."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

def run_model(runner, weights, precision, steps, tokens):
    start = perf_counter()
    command = [str(runner), "run", str(weights), precision, str(steps), *map(str, tokens)]
    got = json.loads(subprocess.check_output(command, text=True, timeout=180))
    if len(got) != steps:
        raise RuntimeError("Unexpected generation length")
    return got, (perf_counter()-start)*1000

def main():
    p = argparse.ArgumentParser()
    for name in ("reference", "runner", "weights", "output"):
        p.add_argument(f"--{name}", required=True, type=Path)
    p.add_argument("--with-quantized-kv", action="store_true")
    args = p.parse_args()
    ref = json.loads(args.reference.read_text(encoding="utf-8"))
    cases = ref["cases"]
    if len(cases) != 3 or any(len(c["greedy_token_ids"]) != 32 or not c["prompt_token_ids"] for c in cases):
        raise RuntimeError("Expected three 32-token golden cases")
    revision, compiler, flags = subprocess.check_output([str(args.runner), "build-info"], text=True).splitlines()
    data = {"timestamp_utc":datetime.now(timezone.utc).isoformat(), "git_commit":revision,
            "compiler_or_runtime_version":compiler, "build_flags":flags,
            "host_cpu_model":os.environ.get("EB_CPU_MODEL",os.environ.get("PROCESSOR_IDENTIFIER","")),
            "reference_revision":ref["git_commit"], "model_revision":ref["revision"], "cases":[]}
    modes = ("fp32","fp16","int8") if args.with_quantized_kv else ("fp32",)
    passed = True
    for idx, case in enumerate(cases, 1):
        expected = case["greedy_token_ids"]
        row = {"case":idx, "prompt":case["prompt"], "expected":expected, "runs":{}}
        for mode in modes:
            got, ms = run_model(args.runner, args.weights, mode, len(expected), case["prompt_token_ids"])
            matched = sum(a==b for a,b in zip(got,expected))
            row["runs"][mode] = {"matched_token_positions":matched, "token_ids":got, "wall_ms":ms}
            if mode!="fp32":
                command=[str(args.runner),"compare-kv",str(args.weights),mode,str(len(expected)),
                         *map(str,case["prompt_token_ids"]),*map(str,expected)]
                same=json.loads(subprocess.check_output(command,text=True,timeout=180))
                row["runs"][mode]["same_prefix"]=same
                print(f"case {idx} {mode} same-prefix: {same}",flush=True)
            print(f"case {idx} {mode}: {matched}/{len(expected)} ({ms:.1f} ms)",flush=True)
            if mode=="fp32" and got!=expected:
                passed = False
                print("expected:",expected,"actual:",got,flush=True)
        data["cases"].append(row)
    os.makedirs(args.output.parent, exist_ok=True)
    tmp=args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2)+"\n",encoding="utf-8")
    tmp.replace(args.output)
    if not passed:
        raise SystemExit("FP32 token gate failed")

if __name__=="__main__":
    main()
