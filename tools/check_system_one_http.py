"""Probe the local /v1/systemone HTTP contract using a synthetic maintenance case."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError
from urllib.request import build_opener, ProxyHandler, Request

QUESTIONS = {
    "manual": {"type": "choice", "instructions": "Which source should the technician consult?",
               "criteria": {"live": "current counters", "guide": "written maintenance instructions"}},
    "severity": {"type": "score", "instructions": "Rate urgency.",
                 "criteria": ["routine", "inspect soon", "urgent"]},
    "review": {"type": "noul", "instructions": "Does the technician ask for written instructions?"}
}
STATE = "A technician asks for the written fan-filter replacement procedure. No active alarm."


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--url", required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    client = build_opener(ProxyHandler({}))
    def post(payload):
        req = Request(args.url, data=json.dumps(payload).encode(), headers={"Content-Type":"application/json"})
        start = perf_counter()
        try:
            with client.open(req, timeout=45) as resp:
                return resp.status, json.load(resp), (perf_counter()-start)*1000
        except HTTPError as error:
            with error:
                return error.code, json.load(error), (perf_counter()-start)*1000
    base = {"model":"smollm2-135m-q4","state":STATE,"questions":QUESTIONS}
    results = {}
    for calibration in ("raw","null_cal","cyclic"):
        status, body, elapsed = post({**base,"calibration":calibration})
        assert status==200, (status,body)
        ans, usage = body["answers"], body["usage"]
        assert set(ans)==set(QUESTIONS) and usage["calibration"]==calibration and usage["kv_reuse"]
        assert usage["shared_prefix_tokens"]>0 and usage["question_tokens"]>0 and usage["latency_ms"]>0
        if calibration=="raw": assert usage["prefix_steps"]==usage["shared_prefix_tokens"]
        assert set(ans["review"])=={"type","noul"} and 0<=ans["review"]["noul"]<=1
        for key in ("severity","manual"):
            a=ans[key]; probs=a["probabilities"]
            assert all(0<=p<=1 for p in probs.values()) and math.isclose(sum(probs.values()),1)
            assert a["confidence"]==max(probs.values())
        assert ans["manual"]["choice"]==max(ans["manual"]["probabilities"],key=ans["manual"]["probabilities"].get)
        assert math.isclose(ans["severity"]["score"],sum(int(i)*p for i,p in ans["severity"]["probabilities"].items()))
        results[calibration]={"http_ms":elapsed,"response":body}
    invalid = {}
    for name,patch in (("unknown_model",{"model":"example"}),("empty_batch",{"questions":{}}),
                       ("invalid_noul",{"questions":{"q":{**QUESTIONS["review"],"criteria":["no","yes"]}}}),
                       ("too_many_tokens",{"state":" data"*1620,"questions":{"q":{
                           "type":"choice","instructions":"select","criteria":{str(i):" data"*100 for i in range(10)}}}})):
        status, _, _ = post({**base,**patch})
        assert status==422,(name,status)
        invalid[name]=status
    result={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"request":base,"batches":results,
            "invalid_http_status":invalid}
    args.output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("Validated 3 three-question native batches and 4 invalid requests.")


if __name__=="__main__":
    main()

