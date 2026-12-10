"""Verify measured Chrome evidence and the bytes deployed to its worker."""
import hashlib
import json
import math
import statistics
import subprocess

def verify(root):
    folder=root/"frontend/public/wasm"
    m=json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    b=json.loads((root/"artifacts/wasm_browser.json").read_text(encoding="utf-8"))
    measured = m["git_commit"]
    assert measured == b["git_commit"] and len(measured) == 40
    assert all(c in "0123456789abcdef" for c in measured)
    subprocess.run(["git", "merge-base", "--is-ancestor", measured, "HEAD"], cwd=root, check=True)
    # Evidence and documentation are committed after the measured build.
    paths = [".", ":(exclude)artifacts/**", ":(exclude)docs/**", ":(exclude)README.md"]
    subprocess.run(["git", "diff", "--quiet", measured, "HEAD", "--", *paths], cwd=root, check=True)
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *paths], cwd=root, check=True)
    assert b["tested_widths"] == [1280, 390, 320]
    for name in ("e2e_quant_bench", "fsm_ablation", "system_one_eval"):
        assert name in b["api_artifacts"]
        raw = (root / "artifacts" / f"{name}.json").read_bytes()
        assert b["experiment_sha256"][name] == hashlib.sha256(raw).hexdigest()
    assert b["screenshot_sha256"] == hashlib.sha256((root / "artifacts/phase4-ui.png").read_bytes()).hexdigest()
    for k in ("timestamp_utc","host_cpu_model","compiler_or_runtime_version","build_flags"):
        assert m[k] and b[k]
    assert b["cross_origin_isolated"] and b["advisor_cache_hit"] and b["sqlite_journal_mode"]=="wal"
    assert b["headers"]["cross-origin-opener-policy"]=="same-origin"
    assert b["headers"]["cross-origin-embedder-policy"]=="require-corp"
    for name,info in m["files"].items():
        with (folder/name).open("rb") as f:
            assert (folder/name).stat().st_size==info["bytes"]
            assert hashlib.file_digest(f,"sha256").hexdigest()==info["sha256"]
    assert b["wasm_sha256"]==m["files"]["edgebench.wasm"]["sha256"]
    assert (folder/"edgebench.wasm").read_bytes()[:4]==b"\0asm"
    assert [r["threads"] for r in b["runs"]]==[1,4]
    for row in b["runs"]:
        assert row["isolated"] and row["shared"] and row["cosine"]>.995
        for samples,timing in (("baselineSamples","baselineMs"),("quantSamples","q8Ms")):
            assert len(row[samples])==11 and all(math.isfinite(t) and t>0 for t in row[samples])
            assert row[timing]==statistics.median(row[samples])
    print("Phase 4: fixed WASM asset hashes, actual Chrome SIMD at 1 and 4 threads, and API cache.")
