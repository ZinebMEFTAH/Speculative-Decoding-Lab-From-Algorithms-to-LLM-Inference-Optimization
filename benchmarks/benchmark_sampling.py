"""Speed benchmark with sampling: normal sampling vs. ours vs. Hugging Face, K=4.

Sampled texts differ from run to run, so there is no baseline to compare with and
runs can have different lengths. Speed is reported as time per token. Correctness is
checked in tests/test_speculative_sampling.py.

Usage (from the speculative-decoding-lab folder):
    python benchmarks/benchmark_sampling.py
    python benchmarks/benchmark_sampling.py --target Qwen/Qwen3-4B-Base
"""

import json
import random
import statistics

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from benchmark_v1 import DRAFT_ID, MAX_NEW_TOKENS, SEED, fix_draft_length, timed
from baseline_greedy import PROMPTS, parse_target, pick_device
from speculative_greedy import eos_id_set
from speculative_sampling import speculative_sample

K = 4
TEMPERATURES = [0.7, 1.0]
REPETITIONS = 10
MODES = ["target_sampling", "speculative_k4", "hf_assisted_k4"]


def make_runner(mode, tokenizer, draft_model, target_model, eos_ids, device):
    """Return a function (prompt, temperature, seed) -> (number of tokens, stats or None)."""
    if mode == "speculative_k4":
        def run(prompt, temperature, seed):
            generator = torch.Generator(device).manual_seed(seed)
            generated, stats = speculative_sample(
                draft_model, target_model, tokenizer(prompt)["input_ids"], K, MAX_NEW_TOKENS,
                eos_ids, temperature, generator, device
            )
            return len(generated), stats
    else:
        assistant = draft_model if mode == "hf_assisted_k4" else None

        def run(prompt, temperature, seed):
            torch.manual_seed(seed)
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            with torch.no_grad():
                # top_k=0 and top_p=1 turn off filtering, like in our version.
                output_ids = target_model.generate(
                    **inputs, do_sample=True, temperature=temperature, top_k=0, top_p=1.0,
                    max_new_tokens=MAX_NEW_TOKENS, assistant_model=assistant,
                    pad_token_id=tokenizer.eos_token_id,
                )
            return output_ids.shape[1] - inputs["input_ids"].shape[1], None
    return run


def main():
    target_id, results_dir = parse_target()
    device, dtype = pick_device()
    print(f"Loading {target_id} and {DRAFT_ID} on {device} ({dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(target_id)
    target_model = AutoModelForCausalLM.from_pretrained(target_id, dtype=dtype).to(device).eval()
    draft_model = AutoModelForCausalLM.from_pretrained(DRAFT_ID, dtype=dtype).to(device).eval()
    eos_ids = eos_id_set(GenerationConfig.from_pretrained(target_id).eos_token_id)
    fix_draft_length(draft_model, K)

    print("Warm-up...")
    runners = {}
    for mode in MODES:
        runners[mode] = make_runner(mode, tokenizer, draft_model, target_model, eos_ids, device)
        for prompt in PROMPTS:
            runners[mode](prompt, 1.0, SEED)

    rng = random.Random(SEED)
    jobs = [(mode, t, prompt) for mode in MODES for t in TEMPERATURES for prompt in PROMPTS]
    measurements = []
    for repetition in range(1, REPETITIONS + 1):
        print(f"Repetition {repetition}/{REPETITIONS}")
        rng.shuffle(jobs)
        for mode, temperature, prompt in jobs:
            (tokens, stats), elapsed = timed(
                lambda p: runners[mode](p, temperature, seed=repetition), prompt
            )
            row = {
                "mode": mode, "temperature": temperature, "prompt": prompt,
                "repetition": repetition, "output_tokens": tokens,
                "elapsed_s": elapsed, "ms_per_token": elapsed / tokens * 1000,
            }
            if stats:
                row["drafted"] = sum(s["drafted"] for s in stats)
                row["accepted"] = sum(s["accepted"] for s in stats)
            measurements.append(row)

    summary = []
    print("\nTemperature  mode              ms per token   guesses accepted")
    for temperature in TEMPERATURES:
        for mode in MODES:
            rows = [m for m in measurements if (m["mode"], m["temperature"]) == (mode, temperature)]
            line = {
                "temperature": temperature,
                "mode": mode,
                "median_ms_per_token": statistics.median(r["ms_per_token"] for r in rows),
            }
            acceptance = ""
            if mode == "speculative_k4":
                line["acceptance"] = sum(r["accepted"] for r in rows) / sum(r["drafted"] for r in rows)
                acceptance = f"{line['acceptance']:.0%}"
            summary.append(line)
            print(f"{temperature:11}  {mode:16s} {line['median_ms_per_token']:13.1f}   {acceptance:>16}")

    report = {
        "draft_model_id": DRAFT_ID,
        "target_model_id": target_id,
        "device": device,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else "Apple GPU",
        "dtype": str(dtype).replace("torch.", ""),
        "k": K,
        "max_new_tokens": MAX_NEW_TOKENS,
        "repetitions": REPETITIONS,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        "summary": summary,
        "measurements": measurements,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    output_path = results_dir / "benchmark_sampling.json"
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nSaved results to {output_path}")


if __name__ == "__main__":
    main()
