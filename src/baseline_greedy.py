"""Milestone 1: greedy-decoding baseline with the target model.

Runs ordinary autoregressive greedy generation on three fixed prompts and
saves the results as JSON. Later, our speculative decoding implementation
must produce exactly the same generated token IDs.

Usage (from the speculative-decoding-lab folder):
    python src/baseline_greedy.py
    python src/baseline_greedy.py --target Qwen/Qwen3-4B-Base
"""

import argparse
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

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def pick_device():
    """Use an NVIDIA GPU (CUDA) or Apple MPS, with float16. CPU would be too slow and heavy."""
    if torch.cuda.is_available():
        return "cuda", torch.float16
    if torch.backends.mps.is_available():
        return "mps", torch.float16
    raise SystemExit("No GPU found (CUDA or Apple MPS). Stopping.")


def parse_target():
    """Read --target. Returns (model ID, results folder).

    Other targets get their own folder, so they never replace the main results.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default=MODEL_ID, help="target model ID")
    target_id = parser.parse_args().target
    if target_id == MODEL_ID:
        return target_id, RESULTS_DIR
    return target_id, RESULTS_DIR / target_id.split("/")[-1]


def main():
    target_id, results_dir = parse_target()
    device, dtype = pick_device()
    print(f"Loading {target_id} on {device} ({dtype})...")

    tokenizer = AutoTokenizer.from_pretrained(target_id)
    model = AutoModelForCausalLM.from_pretrained(target_id, dtype=dtype).to(device)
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
        "model_id": target_id,
        "device": device,
        "dtype": str(dtype).replace("torch.", ""),
        "generation_config": GENERATION_CONFIG,
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "results": results,
    }

    output_path = results_dir / "baseline_greedy.json"
    results_dir.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nSaved results to {output_path}")


if __name__ == "__main__":
    main()
