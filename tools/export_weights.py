"""Export pinned Hugging Face FP32/Q8/Q4 weights and PyTorch references."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as transformers_version

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "5a33ba103645800d7b3790c4448546c1b73efc71"
PROMPTS = (
    "What should I check when a gateway misses three MQTT heartbeats?",
    "Summarize the cause of a sensor timeout in one sentence.",
    "What is the difference between CPU latency and throughput?",
)
HEADER, ENTRY, GROUP = 256, 128, 32

def packed(array, mode):
    if mode == 0 or array.ndim != 2 or array.shape[1] % GROUP:
        return 0, np.asarray(array, dtype="<f4").tobytes()
    groups = array.reshape(-1, GROUP)
    bound = 127 if mode == 1 else 7
    scales = np.max(np.abs(groups), axis=1) / np.float32(bound)
    normalized = np.divide(groups, scales[:, None], out=np.zeros_like(groups), where=scales[:, None] != 0)
    rounded = np.copysign(np.floor(np.abs(normalized) + np.float32(.5)), normalized)
    values = np.clip(rounded, -bound if mode == 1 else -8, bound).astype(np.int8)
    if mode == 1:
        digits = values.view(np.uint8)
    else:
        biased = (values + 8).astype(np.uint8)
        digits = biased[:, :16] | (biased[:, 16:] << 4)
    records = np.empty((len(scales), 4 + digits.shape[1]), dtype=np.uint8)
    records[:, :4] = scales.astype("<f4").view(np.uint8).reshape(-1, 4)
    records[:, 4:] = digits
    return mode, records.tobytes()

def write_ebm(path, tensors, config, mode):
    temporary = path.with_suffix(".partial")
    entries = []
    with temporary.open("w+b") as out:
        out.seek(HEADER + ENTRY * len(tensors))
        for name, tensor in tensors:
            array = tensor.detach().cpu().numpy()
            encoded = name.encode("ascii")
            if not 0 < len(encoded) < 64 or not 0 < array.ndim <= 4:
                raise ValueError("Tensor does not fit the directory: " + name)
            dtype, data = packed(array, mode)
            out.write(bytes((-out.tell()) % 64))
            offset = out.tell()
            out.write(data)
            dimensions = (*array.shape, *((0,) * (4 - array.ndim)))
            entries.append(struct.pack("<64sII4QQQ8x", encoded, dtype, array.ndim, *dimensions, offset, len(data)))
        out.seek(HEADER)
        for entry in entries:
            out.write(entry)
        out.seek(HEADER)
        digest = hashlib.file_digest(out, "sha256").hexdigest()
        out.seek(0)
        head = struct.pack(
            "<4s11I2fI64s", b"EBM1", 1, mode, GROUP,
            config.hidden_size, config.intermediate_size, config.num_hidden_layers,
            config.num_attention_heads, config.num_key_value_heads, config.vocab_size,
            config.max_position_embeddings, int(config.tie_word_embeddings),
            config.rope_theta, config.rms_norm_eps, len(tensors), digest.encode("ascii"),
        )
        out.write(head.ljust(HEADER, b"\0"))
    temporary.replace(path)
    return {"path": path.as_posix(), "bytes": path.stat().st_size, "sha256_payload": digest, "quant_mode": mode}

def stats(x):
    return {"shape": list(x.shape), "mean": x.mean().item(), "std": x.std(unbiased=False).item(),
            "min": x.min().item(), "max": x.max().item()}

@torch.inference_mode()
def reference(model, tokenizer, prompt):
    ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True,
                                        add_generation_prompt=True, return_tensors="pt")
    result = model(ids, use_cache=True, output_hidden_states=True)
    layers = {"first": stats(result.hidden_states[1]), "last": stats(result.hidden_states[-1])}
    new_ids = []
    for i in range(32):
        token = result.logits[:, -1].argmax(dim=-1, keepdim=True)
        new_ids.append(token.item())
        if i != 31:
            result = model(token, past_key_values=result.past_key_values, use_cache=True)
    return {"prompt": prompt, "prompt_token_ids": ids[0].tolist(), "greedy_token_ids": new_ids, "activations": layers}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/hf_reference.json"))
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=args.local_only)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, use_safetensors=True,
                                               torch_dtype=torch.float32, local_files_only=args.local_only).eval()
    tensors = [(key, value) for key, value in sorted(model.state_dict().items())
               if not (model.config.tie_word_embeddings and key == "lm_head.weight")]
    args.weights.mkdir(parents=True, exist_ok=True)
    exports = []
    for mode, name in enumerate(("fp32", "q8", "q4")):
        asset = write_ebm(args.weights / f"smollm2-{name}.ebm", tensors, model.config, mode)
        print(asset, flush=True)
        exports.append(asset)
    data = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "host_cpu_model": os.environ["EB_CPU_MODEL"],
        "compiler_or_runtime_version": f"Python {sys.version.split()[0]}, torch {torch.__version__}, transformers {transformers_version}",
        "build_flags": "torch.float32, CPU, threads=4, greedy fixed length 32; EBM quant group 32 and FP32 scale",
        "model": MODEL, "revision": REVISION, "tensor_count": len(tensors), "exports": exports,
        "cases": [reference(model, tokenizer, prompt) for prompt in PROMPTS],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".partial")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(f"Verified {len(data['cases'])} PyTorch reference cases")

if __name__ == "__main__":
    main()
