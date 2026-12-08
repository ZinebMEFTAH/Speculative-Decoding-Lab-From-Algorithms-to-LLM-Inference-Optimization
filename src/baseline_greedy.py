"""Milestone 1: greedy-decoding baseline with the target model.

Runs ordinary autoregressive greedy generation on three fixed prompts and
saves the results as JSON. Later, our speculative decoding implementation
must produce exactly the same generated token IDs.

Usage (from the speculative-decoding-lab folder):
    python src/baseline_greedy.py
"""

import json
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-1.7B-Base"

# Three fixed prompts: a factual sentence, a code snippet, and a short story.
PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "Once upon a time, in a small village,",
]

GENERATION_CONFIG = {
    "do_sample": False,
    "use_cache": True,
    "max_new_tokens": 32,
}

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "results" / "baseline_greedy.json"


def pick_device():
    """Use Apple MPS with float16. Stop if MPS is missing (CPU float32 needs too much memory)."""
    if not torch.backends.mps.is_available():
        raise SystemExit(
            "Apple MPS is not available. Running this model on CPU needs float32 "
            "(about 8 GB of memory), which is not safe on this machine. Stopping."
        )
    return "mps", torch.float16


def main():
    device, dtype = pick_device()
    print(f"Loading {MODEL_ID} on {device} ({dtype})...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device)
    model.eval()

    results = []
    for prompt in PROMPTS:
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        input_ids = inputs["input_ids"]

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                **GENERATION_CONFIG,
                pad_token_id=tokenizer.eos_token_id,
            )

        # Keep only the new tokens (drop the prompt part).
        generated_ids = output_ids[0, input_ids.shape[1]:].tolist()
        continuation = tokenizer.decode(generated_ids, skip_special_tokens=True)

        print(f"\nPrompt: {prompt!r}\nContinuation: {continuation!r}")
        results.append({
            "prompt": prompt,
            "input_token_ids": input_ids[0].tolist(),
            "generated_token_ids": generated_ids,
            "generated_text": continuation,
        })

    report = {
        "model_id": MODEL_ID,
        "device": device,
        "dtype": str(dtype).replace("torch.", ""),
        "generation_config": GENERATION_CONFIG,
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "results": results,
    }

    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nSaved results to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
