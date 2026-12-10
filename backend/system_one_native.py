"""Encode System One requests into the native runner's length-prefixed batch protocol."""
import json
import math
import subprocess

HEADER = "Read the state. For each question, select the best matching answer label.\nState:\n"


def _ids(tokenizer, text):
    encoded = tokenizer.encode(text, add_special_tokens=False)
    return list(encoded.ids if hasattr(encoded, "ids") else encoded)


def _counted(values):
    return " ".join(map(str, [len(values), *values]))


def encode_batch(tokenizer, state, questions, calibration="raw", temperature=1.0, reuse=True):
    """Return runner stdin and actual shared prefix length (excluding the null prefix)."""
    if not isinstance(state, str) or not 1 <= len(questions) <= 128:
        raise ValueError("Expected a state and 1 to 128 questions")
    if calibration not in {"raw", "null_cal", "cyclic"} or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Invalid calibration or temperature")
    prefix = _ids(tokenizer, HEADER + state)
    prior = _ids(tokenizer, HEADER + "[N/A]")
    parts = [calibration, str(temperature), str(int(reuse)), _counted(prefix), _counted(prior), str(len(questions))]
    for question in questions.values():
        kind, instruction = question["type"], question["instructions"]
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Provide nonempty question instructions")
        if kind == "choice":
            criteria = question["criteria"]
            if not isinstance(criteria, dict):
                raise ValueError("Expected a choice dictionary")
            descriptions = [f"{name}: {desc}" for name, desc in criteria.items()]
            labels = list("ABCDEFGHIJ"[:len(descriptions)])
        elif kind == "score":
            descriptions = question["criteria"]
            if not isinstance(descriptions, list):
                raise ValueError("Expected an ordered list of score descriptions")
            labels = [str(i) for i in range(len(descriptions))]
        elif kind == "noul":
            descriptions = ["No", "Yes"]
            labels = ["No", "Yes"]
        else:
            raise ValueError("Unknown decision primitive")
        if not 2 <= len(descriptions) <= 10:
            raise ValueError("Expected 2 to 10 outcomes")
        separator = "" if kind == "score" else " "
        candidate_ids = [_ids(tokenizer, separator + label) for label in labels]
        if any(len(ids) != 1 for ids in candidate_ids) or len({ids[0] for ids in candidate_ids}) != len(labels):
            raise ValueError("Each response label must map to one distinct next token")
        rotations = len(labels) if calibration == "cyclic" and kind == "choice" else 1
        parts.extend([kind, _counted([x[0] for x in candidate_ids]), str(rotations)])
        for shift in range(rotations):
            choices = descriptions[shift:] + descriptions[:shift]
            rows = "\n".join(f"{label}. {desc}" for label, desc in zip(labels, choices))
            ending = "Answer: " if kind == "score" else "Answer:"
            tail = _ids(tokenizer, f"\nQuestion: {instruction}\n{rows}\n{ending}")
            # Cap local service memory and latency below the checkpoint context limit.
            if max(len(prefix), len(prior)) + len(tail) > 2048:
                raise ValueError("Request exceeds the 2048-token service budget")
            parts.append(_counted(tail))
    return "\n".join(parts) + "\n", len(prefix)


def run_native(runner, weights, payload, timeout=90):
    result = subprocess.run([str(runner), str(weights)], input=payload, text=True,
                            capture_output=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "Native System One evaluation failed")
    return json.loads(result.stdout)

