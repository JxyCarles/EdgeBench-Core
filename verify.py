"""Validate Phase 1 artifacts against local weight bytes and benchmark dimensions."""
from pathlib import Path
import hashlib
import json
import math
import struct
import subprocess
import sys
from tools.verify_phase2 import verify as verify_phase2
from tools.verify_phase3 import verify as verify_phase3
from tools.verify_phase4 import verify as verify_phase4

def main():
    root = Path(__file__).resolve().parent
    artifact_commits = {}
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "engine", "benchmarks", "tools", "CMakeLists.txt", "Build-Local.ps1", "Export-Local.ps1", "Phase2-Local.ps1", "Phase3-Local.ps1", "verify.py"], cwd=root, check=True)
    for name in ("hf_reference", "kernels", "roofline"):
        data = json.loads((root / "artifacts" / f"{name}.json").read_text(encoding="utf-8"))
        for key in ("timestamp_utc", "git_commit", "host_cpu_model", "compiler_or_runtime_version", "build_flags"):
            assert data[key], (name, key)
        commit=data["git_commit"]
        assert len(commit)==40 and all(c in "0123456789abcdef" for c in commit), name
        subprocess.run(["git","merge-base","--is-ancestor",commit,"HEAD"],cwd=root,check=True)
        artifact_commits[name]=commit
        if name == "hf_reference":
            assert len(data["cases"]) == 3
            assert all(len(x["greedy_token_ids"]) == 32 for x in data["cases"])
            for asset in data["exports"]:
                file = root / asset["path"]
                assert file.stat().st_size == asset["bytes"]
                with file.open("rb") as stream:
                    header = stream.read(256)
                    assert header[:4] == b"EBM1" and struct.unpack_from("<I", header, 8)[0] == asset["quant_mode"]
                    assert header[60:124].decode("ascii") == asset["sha256_payload"] == hashlib.file_digest(stream, "sha256").hexdigest()
        if name == "kernels":
            runs = data["runs"]
            assert len(runs) == 72
            assert all(math.isfinite(r["median_ms"]) and r["median_ms"] > 0 for r in runs)
            assert all(r["max_abs_diff"] < 1e-4 for r in runs if r["kernel"] in ("v0","v1","v2","v3"))
            assert all(r["cosine_similarity"] > (.995 if r["kernel"]=="v4_q8" else .975) for r in runs if r["kernel"].startswith("v4"))
        if name == "roofline":
            assert len(data["ceilings"]) == 2 and len(data["points"]) == 72
            assert all(math.isfinite(row["stream_gb_s"]) and row["stream_gb_s"] > 0 for row in data["ceilings"])
            assert all(row["fma_gflops"] is not None and row["fma_gflops"] > 0 for row in data["ceilings"])
    assert artifact_commits["kernels"]==artifact_commits["roofline"]
    print("Phase 1: checked 3 hashed model exports, 3 PyTorch references, 72 kernel rows and 72 Roofline points.")

if __name__ == "__main__":
    if sys.argv[1:] not in ([],["--phase2"],["--phase3"],["--phase4"]):
        raise SystemExit("Usage: verify.py [--phase2|--phase3|--phase4]")
    main()
    if sys.argv[1:]:
        verify_phase2(Path(__file__).resolve().parent)
    if sys.argv[1:] in (["--phase3"],["--phase4"]):
        verify_phase3(Path(__file__).resolve().parent)

    if sys.argv[1:]==["--phase4"]:
        verify_phase4(Path(__file__).resolve().parent)
