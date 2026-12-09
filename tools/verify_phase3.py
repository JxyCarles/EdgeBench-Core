import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess

def verify(root: Path):
    data=json.loads((root/"artifacts/fsm_eval.json").read_text(encoding="utf-8"))
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip()
    revision=data["git_commit"]
    assert len(revision)==40 and all(c in "0123456789abcdef" for c in revision)
    subprocess.run(["git","merge-base","--is-ancestor",revision,commit],cwd=root,check=True)
    assert all(data[k] for k in ("timestamp_utc","host_cpu_model","compiler_or_runtime_version","build_flags"))
    with (root/"tools/tool_call.schema.json").open("rb") as stream:
        assert data["schema_sha256"]==hashlib.file_digest(stream,"sha256").hexdigest()
    assert len(data["cases"])==data["case_count"]==30
    for name in ("bare","fsm"):
        for key in ("json_parseable","schema_valid","tool_correct"):
            assert data["summary"][name][key]==sum(r["runs"][name][key] for r in data["cases"])
    assert all(r["runs"]["fsm"]["schema_valid"] and r["runs"]["fsm"]["stop"]=="schema" for r in data["cases"])
    samples=sorted(t for r in data["cases"] for t in r["runs"]["fsm"]["mask_us"])
    assert all(math.isfinite(t) and t>=0 for t in samples)
    assert len(samples)==data["mask_latency_us"]["count"]
    assert samples[math.ceil(.95*len(samples))-1]==data["mask_latency_us"]["p95"]<500
    assert math.isclose(statistics.mean(samples),data["mask_latency_us"]["mean"]) and statistics.mean(samples)<500
    print("Phase 3: 30/30 structured objects, verified report and measured mask latency.")
