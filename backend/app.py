from contextlib import asynccontextmanager
import hashlib
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .advisor import explain,run_id
from .storage import Store
from .system_one_api import router as system_one_router

ROOT=Path(__file__).resolve().parent.parent
STORE=Store(Path(os.environ.get("EDGEBENCH_DB",ROOT/"runtime"/"edgebench-core.sqlite3")))

@asynccontextmanager
async def lifespan(app):
    STORE.ingest(Path(os.environ.get("EDGEBENCH_ARTIFACTS",ROOT/"artifacts")))
    yield

app=FastAPI(title="EdgeBench-Core local metrics",lifespan=lifespan)
app.include_router(system_one_router)

class AdviceRequest(BaseModel):
    run_id:str=Field(max_length=240,min_length=1)

@app.get("/healthz")
def health():
    data,_=STORE.snapshot()
    with STORE.connect() as db:
        journal=db.execute("PRAGMA journal_mode").fetchone()[0]
    return {"ok":True,"artifacts":sorted(data),"journal_mode":journal}

@app.get("/api/data")
def data():
    records,digests=STORE.snapshot()
    for row in records["kernels"]["runs"]:
        row["run_id"]=run_id(row)
    return {"datasets":records,"sha256":digests}

@app.post("/api/advice")
def advice(request:AdviceRequest):
    data,digests=STORE.snapshot()
    key=hashlib.sha256(("advisor-v1|"+digests["kernels"]+digests["roofline"]+request.run_id).encode()).hexdigest()
    try:
        answer,cached=STORE.cached_advice(key,lambda: explain(data,request.run_id))
    except KeyError:
        raise HTTPException(404,"Unknown measured run") from None
    return {**answer,"cached":cached}
