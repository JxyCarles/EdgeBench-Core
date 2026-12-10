"""Small SQLite WAL mirror of locally measured artifacts."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sqlite3

SOURCES={"kernels":"kernels.json","roofline":"roofline.json","kv":"kv_bench.json",
         "fsm":"fsm_eval.json","llama":"llama_cpp_compare.json"}

OPTIONAL_SOURCES = {
    "e2e_quant_bench": "e2e_quant_bench.json",
    "fsm_ablation": "fsm_ablation.json",
    "system_one_eval": "system_one_eval.json",
}

class Store:
    def __init__(self, path: Path):
        self.path=path

    @contextmanager
    def connect(self):
        db=sqlite3.connect(self.path,timeout=10)
        db.row_factory=sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def ingest(self, folder):
        # Read every input before opening a transaction. An incomplete release
        # cannot replace part of the currently valid snapshot.
        material=[]
        for name, file in (SOURCES | OPTIONAL_SOURCES).items():
            try:
                raw = (folder / file).read_bytes()
            except FileNotFoundError:
                if name in OPTIONAL_SOURCES:
                    continue
                raise
            payload=json.loads(raw)
            if not all(payload[k] for k in ("timestamp_utc","git_commit","host_cpu_model")):
                raise ValueError(f"{file} has no provenance")
            if name=="fsm":
                payload={k:payload[k] for k in ("case_count","summary","mask_latency_us","git_commit","timestamp_utc")}
            material.append((name,hashlib.sha256(raw).hexdigest(),json.dumps(payload,separators=(",",":"))))
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("CREATE TABLE IF NOT EXISTS artifacts (name TEXT PRIMARY KEY, sha TEXT NOT NULL, payload TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS advisor_cache (id TEXT PRIMARY KEY, answer TEXT NOT NULL)")
            before=dict(db.execute("SELECT name,sha FROM artifacts").fetchall())
            updated={name:sha for name,sha,_ in material}
            db.executemany("INSERT INTO artifacts VALUES (?,?,?) ON CONFLICT(name) DO UPDATE SET sha=excluded.sha,payload=excluded.payload",material)
            db.executemany("DELETE FROM artifacts WHERE name=?", [(name,) for name in OPTIONAL_SOURCES.keys() - updated.keys()])
            if any(before.get(name) != updated[name] for name in SOURCES):
                db.execute("DELETE FROM advisor_cache")

    def health(self):
        with self.connect() as db:
            names = [row[0] for row in db.execute("SELECT name FROM artifacts ORDER BY name")]
            journal = db.execute("PRAGMA journal_mode").fetchone()[0]
        return {"ok": True, "artifacts": names, "journal_mode": journal}

    def snapshot(self):
        with self.connect() as db:
            records=db.execute("SELECT name,sha,payload FROM artifacts").fetchall()
        return ({r["name"]:json.loads(r["payload"]) for r in records}, {r["name"]:r["sha"] for r in records})

    def cached_advice(self,key,build):
        with self.connect() as db:
            row=db.execute("SELECT answer FROM advisor_cache WHERE id=?",(key,)).fetchone()
            if row is not None:
                return json.loads(row[0]),True
            answer=build()
            write=db.execute("INSERT OR IGNORE INTO advisor_cache VALUES (?,?)",(key,json.dumps(answer)))
            if not write.rowcount:
                row=db.execute("SELECT answer FROM advisor_cache WHERE id=?",(key,)).fetchone()
                return json.loads(row[0]),True
            return answer,False
