"""Initial latency benchmark: target greedy vs. speculative decoding (K=1, K=4)
vs. Hugging Face assisted generation (K=4), used only as a reference.

Uses the same prompts, models, device, dtype and generation settings as the
validated runs. Models are loaded before timing; each configuration gets a
warm-up pass over all prompts, then 6 measured repetitions per prompt. Runs are
shuffled, because running one configuration after another favored the last one.
Every output is checked against the saved baseline_greedy.json; any mismatch stops
the benchmark, because its timings would not be valid.

Usage (from the speculative-decoding-lab folder):
    python benchmarks/benchmark_v1.py
    python benchmarks/benchmark_v1.py --target Qwen/Qwen3-4B-Base

Run src/baseline_greedy.py with the same --target first.
"""

import json
import platform
import random
import statistics
import sys
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from baseline_greedy import GENERATION_CONFIG, PROMPTS, parse_target, pick_device  # noqa: E402
from speculative_greedy import (  # noqa: E402
    DRAFT_ID,
    MAX_NEW_TOKENS,
    eos_id_set,
    speculative_generate,
)

REPETITIONS = 6
SEED = 0  # same run order every time
CONFIGS = [
    {"name": "target_greedy", "k": None},
    {"name": "speculative_k1", "k": 1},
    {"name": "speculative_k4", "k": 4},
    {"name": "hf_assisted_k4", "k": 4},
]


def fix_draft_length(draft_model, k):
    """Make Hugging Face draft k tokens, like ours.

    By default it drafts up to 20 tokens and stops early when unsure.
    """
    draft_model.generation_config.num_assistant_tokens = k
    draft_model.generation_config.num_assistant_tokens_schedule = "constant"
    draft_model.generation_config.assistant_confidence_threshold = 0


def make_runner(config, tokenizer, draft_model, target_model, eos_ids, device):
    """Return a function prompt -> generated token IDs for one configuration."""
    if config["name"].startswith("speculative"):
        def run(prompt, streamer=None):
            input_ids = tokenizer(prompt)["input_ids"]
            generated, _ = speculative_generate(
                draft_model, target_model, input_ids, config["k"], MAX_NEW_TOKENS, eos_ids, device,
                streamer=streamer,
            )
            return generated
    else:
        # Same call as src/baseline_greedy.py, plus the draft model for assisted generation.
        assistant = None
        if config["name"] == "hf_assisted_k4":
            assistant = draft_model
            fix_draft_length(assistant, config["k"])

        def run(prompt, streamer=None):
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            with torch.no_grad():
                output_ids = target_model.generate(
                    **inputs, **GENERATION_CONFIG, assistant_model=assistant,
                    pad_token_id=tokenizer.eos_token_id, streamer=streamer,
                )
            return output_ids[0, inputs["input_ids"].shape[1]:].tolist()
    return run


def timed(run, prompt):
    """Run one generation and return (generated IDs, elapsed seconds)."""
    torch.accelerator.synchronize()  # wait for the GPU, works on CUDA and MPS
    start = time.perf_counter()
    generated = run(prompt)
    torch.accelerator.synchronize()
    return generated, time.perf_counter() - start


def check_output(config_name, prompt, generated, expected):
    if generated != expected:
        raise SystemExit(
            f"MISMATCH for {config_name}, prompt {prompt!r}: output differs from "
            "baseline_greedy.json. Timings are not valid; stopping to investigate."
        )


def summarize(rows):
    latencies = [r["elapsed_s"] for r in rows]
    speeds = [r["tokens_per_s"] for r in rows]
    return {
        "n": len(rows),
        "median_latency_s": statistics.median(latencies),
        "median_tokens_per_s": statistics.median(speeds),
        "min_latency_s": min(latencies),
        "max_latency_s": max(latencies),
    }


def main():
    target_id, results_dir = parse_target()
    device, dtype = pick_device()
    baseline = json.loads((results_dir / "baseline_greedy.json").read_text())
    expected = {r["prompt"]: r["generated_token_ids"] for r in baseline["results"]}

    print(f"Loading {DRAFT_ID} and {target_id} on {device} ({dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(target_id)
    # Load the target first: on the 8 GB Mac, loading the draft first made the
    # speculative runs much slower and less steady.
    target_model = AutoModelForCausalLM.from_pretrained(target_id, dtype=dtype).to(device).eval()
    draft_model = AutoModelForCausalLM.from_pretrained(DRAFT_ID, dtype=dtype).to(device).eval()
    eos_ids = eos_id_set(GenerationConfig.from_pretrained(target_id).eos_token_id)

    print("\nWarm-up...")
    runners = {}
    for config in CONFIGS:
        name = config["name"]
        runners[name] = make_runner(config, tokenizer, draft_model, target_model, eos_ids, device)
        for prompt in PROMPTS:
            generated, _ = timed(runners[name], prompt)
            check_output(name, prompt, generated, expected[prompt])

    rng = random.Random(SEED)
    jobs = [(config, i) for config in CONFIGS for i in range(len(PROMPTS))]
    measurements = []  # kept in the order the runs happened
    for repetition in range(1, REPETITIONS + 1):
        print(f"\nRepetition {repetition}")
        rng.shuffle(jobs)
        for config, prompt_index in jobs:
            name, prompt = config["name"], PROMPTS[prompt_index]
            generated, elapsed = timed(runners[name], prompt)
            check_output(name, prompt, generated, expected[prompt])
            measurements.append({
                "config": name,
                "k": config["k"],
                "prompt_id": prompt_index,
                "prompt": prompt,
                "repetition": repetition,
                "output_tokens": len(generated),
                "elapsed_s": elapsed,
                "tokens_per_s": len(generated) / elapsed,
                "matches_baseline": True,
            })
            print(f"  {name:16s} prompt {prompt_index}: {elapsed:.3f} s, "
                  f"{len(generated) / elapsed:.1f} tok/s")

    # Summaries: per configuration and prompt, and per configuration overall.
    summary = {}
    for config in CONFIGS:
        rows = [m for m in measurements if m["config"] == config["name"]]
        summary[config["name"]] = {
            "overall": summarize(rows),
            "per_prompt": {
                str(i): summarize([m for m in rows if m["prompt_id"] == i])
                for i in range(len(PROMPTS))
            },
        }

    report = {
        "draft_model_id": DRAFT_ID,
        "target_model_id": target_id,
        "device": device,
        "dtype": str(dtype).replace("torch.", ""),
        "generation_config": GENERATION_CONFIG,
        "configs": CONFIGS,
        "prompts": PROMPTS,
        "repetitions": REPETITIONS,
        "warmup": "one untimed pass over all prompts per configuration",
        "run_order": f"shuffled in each repetition, seed {SEED}",
        "timer": "time.perf_counter, torch.accelerator.synchronize before start and after end",
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "gpu": torch.cuda.get_device_name() if device == "cuda" else "Apple GPU",
        },
        "all_outputs_match_baseline": True,
        "measurements": measurements,
        "summary": summary,
    }
    output_path = results_dir / "benchmark_v1.json"
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    print("\nMedian latency (s) / median tokens per second")
    for name, s in summary.items():
        per_prompt = "  ".join(
            f"p{i}: {p['median_latency_s']:.3f}s {p['median_tokens_per_s']:.1f}tok/s"
            for i, p in s["per_prompt"].items()
        )
        o = s["overall"]
        print(f"{name:16s} overall: {o['median_latency_s']:.3f}s {o['median_tokens_per_s']:.1f}tok/s | {per_prompt}")
    print(f"\nSaved results to {output_path}")


if __name__ == "__main__":
    main()
