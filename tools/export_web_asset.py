"""Export one real model layer in the layouts expected by the browser kernels."""
import argparse
from array import array
from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path
import os
import struct
import subprocess

TENSOR="model.layers.0.mlp.gate_proj.weight"

def tensor(path):
    with path.open("rb") as f:
        header=f.read(256)
        if header[:4]!=b"EBM1" or len(header)!=256:
            raise ValueError("Invalid EBM header")
        source_digest=header[60:124].decode("ascii")
        if file_digest(f,"sha256").hexdigest()!=source_digest:
            raise ValueError("Original EBM checksum differs")
        f.seek(256)
        count=struct.unpack_from("<I",header,56)[0]
        for _ in range(count):
            name,dtype,ndim,*dims,offset,size=struct.unpack("<64sII4QQQ8x",f.read(128))
            if name.rstrip(b"\0").decode("ascii")==TENSOR:
                if ndim!=2 or offset%64 or offset+size>path.stat().st_size:
                    raise ValueError("Invalid model layer directory")
                f.seek(offset)
                return dtype,dims[:2],f.read(size),source_digest
    raise ValueError("Required tensor missing")

def hash_file(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--compiler",required=True)
    cli.add_argument("--cpu",required=True)
    args=cli.parse_args()
    fp,shape,raw,fp_sha=tensor(Path("weights/smollm2-fp32.ebm"))
    q,shape2,packed,q_sha=tensor(Path("weights/smollm2-q8.ebm"))
    n,k=shape
    if shape2!=shape or fp!=0 or q!=1 or k%32 or len(raw)!=4*n*k or len(packed)!=36*n*(k//32):
        raise ValueError("Model tensor precision or dimensions differ")
    matrix=array("f",raw)
    transposed=array("f",(matrix[row*k+column] for column in range(k) for row in range(n)))
    args.output.mkdir(exist_ok=True,parents=True)
    (args.output/"gate-fp32.bin").write_bytes(transposed.tobytes())
    (args.output/"gate-q8.bin").write_bytes(packed)
    files={name:{"bytes":(args.output/name).stat().st_size,"sha256":hash_file(args.output/name)}
           for name in ("gate-fp32.bin","gate-q8.bin","edgebench.wasm","edgebench.mjs")}
    data={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"git_commit":subprocess.check_output(
            ["git","rev-parse","HEAD"],text=True).strip(),"host_cpu_model":args.cpu,
          "compiler_or_runtime_version":args.compiler,"build_flags":"C++20 -O3 -msimd128 -pthread pool=4",
          "tensor":TENSOR,"rows":n,"cols":k,"weights_payload_sha256":{"fp32":fp_sha,"q8":q_sha},"files":files}
    (args.output/"manifest.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"rows":n,"cols":k,"files":files}))

if __name__=="__main__":
    main()
