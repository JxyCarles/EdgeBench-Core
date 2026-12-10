"""Optional local System One inference over a fixed Q4 model."""
from functools import lru_cache
import math
import os
from pathlib import Path
from subprocess import SubprocessError, TimeoutExpired
from threading import BoundedSemaphore
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from .system_one_native import encode_batch, run_native

router = APIRouter()
ROOT = Path(__file__).resolve().parents[1]
SLOT = BoundedSemaphore(1)
MODEL = "smollm2-135m-q4"
Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=96)]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=512)]


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["choice", "score", "noul"]
    instructions: Text
    criteria: dict[Label, Text] | list[Text] | None = None

    @model_validator(mode="after")
    def validate_criteria(self):
        if self.type == "noul":
            if self.criteria is not None:
                raise ValueError("noul takes no criteria")
        else:
            expected = dict if self.type == "choice" else list
            if not isinstance(self.criteria, expected) or not 2 <= len(self.criteria) <= 10:
                raise ValueError("Expected 2 to 10 criteria of the requested type")
        return self


class DecisionBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: Literal["smollm2-135m-q4"] = MODEL
    state: str = Field(min_length=1, max_length=8192)
    questions: dict[Label, Question] = Field(min_length=1, max_length=16)
    calibration: Literal["raw", "null_cal", "cyclic"] = "raw"
    temperature: float = Field(default=1.0, gt=0, le=100, allow_inf_nan=False)


@lru_cache(maxsize=1)
def load_tokenizer(filename):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(filename)


def format_answer(question, native):
    probabilities = native["probabilities"]
    size = 2 if question.type == "noul" else len(question.criteria)
    if (len(probabilities) != size or any(not math.isfinite(p) or not 0 <= p <= 1 for p in probabilities)
            or not math.isclose(sum(probabilities), 1, abs_tol=1e-7)):
        raise ValueError("Invalid native probability distribution")
    if question.type == "noul":
        return {"type": "noul", "noul": probabilities[1]}
    index = max(range(size), key=probabilities.__getitem__)
    if question.type == "choice":
        keys = list(question.criteria)
        result = {"type": "choice", "choice": keys[index]}
    else:
        keys = [str(i) for i in range(size)]
        result = {"type": "score", "legend": dict(zip(keys, question.criteria)),
                  "score": sum(i*p for i, p in enumerate(probabilities))}
    return {**result, "probabilities": dict(zip(keys, probabilities)), "confidence": probabilities[index]}


@router.post("/v1/systemone")
def decide(request: DecisionBatch):
    tokenizer_path = os.environ.get("EDGEBENCH_SYSTEMONE_TOKENIZER")
    runner = Path(os.environ.get("EDGEBENCH_SYSTEMONE_RUNNER", ROOT/"build"/"eb-systemone.exe"))
    weights = ROOT/"weights"/"smollm2-q4.ebm"
    if not tokenizer_path or not runner.is_file() or not weights.is_file():
        raise HTTPException(503, "Local System One resources unavailable")
    if not SLOT.acquire(blocking=False):
        raise HTTPException(429, "Local inference slot busy")
    try:
        try:
            tokenizer = load_tokenizer(tokenizer_path)
        except Exception as exc:
            raise HTTPException(503, "Local tokenizer unavailable") from exc
        try:
            payload, shared = encode_batch(tokenizer, request.state,
                {key: q.model_dump(exclude_none=True) for key, q in request.questions.items()},
                request.calibration, request.temperature, True)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        try:
            native = run_native(runner, weights, payload, timeout=30)
            answers = {key: format_answer(q, a) for (key, q), a in
                       zip(request.questions.items(), native["answers"], strict=True)}
        except TimeoutExpired as exc:
            raise HTTPException(504, "Local inference timed out") from exc
        except (ValueError, KeyError, TypeError, RuntimeError, SubprocessError, OSError) as exc:
            raise HTTPException(503, "Local inference failed") from exc
        return {"model": MODEL, "answers": answers, "usage": {
            "shared_prefix_tokens": shared, "prefix_steps": native["prefix_steps"],
            "question_tokens": native["question_tokens"], "latency_ms": native["latency_ms"],
            "kv_reuse": True, "calibration": request.calibration}}
    finally:
        SLOT.release()

