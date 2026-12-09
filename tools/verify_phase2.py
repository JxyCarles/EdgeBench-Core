"""Verify the Phase 2 artifacts without overwriting Phase 1 results."""
import json
from pathlib import Path
import subprocess

def read(root, name):
    return json.loads((root/"artifacts"/f"{name}.json").read_text(encoding="utf-8"))

def verify(root: Path):
    forward=read(root,"forward_validation")
    cache=read(root,"kv_bench")
    ref=read(root,"hf_reference")
    current=subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip()
    revision=forward["git_commit"]
    assert cache["git_commit"]==revision and len(revision)==40 and all(c in "0123456789abcdef" for c in revision)
    subprocess.run(["git","merge-base","--is-ancestor",revision,current],cwd=root,check=True)
    for a in (forward,cache):
        assert all(a[k] for k in ("timestamp_utc","host_cpu_model","compiler_or_runtime_version","build_flags"))
    assert forward["reference_revision"]==ref["git_commit"] and forward["model_revision"]==ref["revision"]
    assert len(forward["cases"])==len(ref["cases"])==3
    for actual, expected in zip(forward["cases"],ref["cases"],strict=True):
        assert actual["expected"]==expected["greedy_token_ids"]
        assert actual["runs"]["fp32"]["token_ids"]==expected["greedy_token_ids"]
        assert len(expected["greedy_token_ids"])==32
    runs={r["mode"]:r for r in cache["runs"]}
    assert set(runs)=={"fp32","fp16","int8"} and cache["seq_len"]==1024
    assert all(r["decode_cpp_allocations"]==0 and r["pool_and_index_bytes"]>=r["payload_bytes"]>0 for r in runs.values())
    assert 1-runs["int8"]["pool_and_index_bytes"]/runs["fp32"]["pool_and_index_bytes"]>=.70
    assert 1-runs["int8"]["pool_and_index_bytes"]/runs["fp16"]["pool_and_index_bytes"]>=.45
    print("Phase 2: 96/96 FP32 token ids, no KV hot-path C++ allocations, and both INT8 memory gates.")
