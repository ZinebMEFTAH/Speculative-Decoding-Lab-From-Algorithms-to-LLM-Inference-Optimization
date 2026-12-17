"""Peak memory and time between tokens, for the same modes as benchmark_v1.py.

This is a separate script because watching every token can slow generation down.
Total times should come from benchmark_v1.py.

Usage (from the speculative-decoding-lab folder):
    python benchmarks/latency_and_memory.py
    python benchmarks/latency_and_memory.py --target Qwen/Qwen3-4B-Base

Run src/baseline_greedy.py with the same --target first.
"""

import json
import random
import statistics
import time

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from benchmark_v1 import CONFIGS, DRAFT_ID, REPETITIONS, SEED, check_output, make_runner
from baseline_greedy import PROMPTS, parse_target, pick_device
from speculative_greedy import eos_id_set


class TokenTimer:
    """Streamer that notes when tokens arrive."""

    def __init__(self):
        self.start = time.perf_counter()
        self.arrivals = []  # (seconds since start, number of tokens)

    def put(self, tokens):
        self.arrivals.append((time.perf_counter() - self.start, tokens.numel()))

    def end(self):
        pass

    def summary(self):
        arrivals = self.arrivals[1:]  # the first one is the prompt
        times = [t for t, _ in arrivals]
        tokens_after_first = sum(n for _, n in arrivals[1:])
        waits = [b - a for a, b in zip(times, times[1:])]
        return {
            "first_token_ms": times[0] * 1000,
            "between_tokens_ms": (times[-1] - times[0]) / tokens_after_first * 1000,
            "longest_wait_ms": max(waits) * 1000,
        }


def peak_memory_gb(name, run, expected):
    """Highest GPU memory used by PyTorch while running all prompts."""
    torch.accelerator.reset_peak_memory_stats()
    for prompt in PROMPTS:
        check_output(name, prompt, run(prompt), expected[prompt])
    return torch.accelerator.max_memory_allocated() / 1e9


def main():
    target_id, results_dir = parse_target()
    device, dtype = pick_device()
    baseline = json.loads((results_dir / "baseline_greedy.json").read_text())
    expected = {r["prompt"]: r["generated_token_ids"] for r in baseline["results"]}
    tokenizer = AutoTokenizer.from_pretrained(target_id)
    eos_ids = eos_id_set(GenerationConfig.from_pretrained(target_id).eos_token_id)

    # Normal generation goes first, before the draft model takes any memory.
    print(f"Loading {target_id} on {device} ({dtype})...")
    target_model = AutoModelForCausalLM.from_pretrained(target_id, dtype=dtype).to(device).eval()
    runners, memory = {}, {}
    draft_model = None
    for config in CONFIGS:
        name = config["name"]
        if name != "target_greedy" and draft_model is None:
            print(f"Loading {DRAFT_ID}...")
            draft_model = AutoModelForCausalLM.from_pretrained(DRAFT_ID, dtype=dtype).to(device).eval()
        runners[name] = make_runner(config, tokenizer, draft_model, target_model, eos_ids, device)
        memory[name] = peak_memory_gb(name, runners[name], expected)

    # The memory runs above also served as warm-up.
    rng = random.Random(SEED)
    jobs = [(name, prompt) for name in runners for prompt in PROMPTS]
    measurements = []
    for repetition in range(1, REPETITIONS + 1):
        print(f"Repetition {repetition}/{REPETITIONS}")
        rng.shuffle(jobs)
        for name, prompt in jobs:
            torch.accelerator.synchronize()
            timer = TokenTimer()
            generated = runners[name](prompt, streamer=timer)
            check_output(name, prompt, generated, expected[prompt])
            measurements.append({"config": name, "prompt": prompt, "repetition": repetition,
                                 **timer.summary()})

    summary = {}
    for name in runners:
        rows = [m for m in measurements if m["config"] == name]
        summary[name] = {"peak_memory_gb": memory[name]}
        for metric in ("first_token_ms", "between_tokens_ms", "longest_wait_ms"):
            summary[name][metric] = statistics.median(r[metric] for r in rows)

    report = {
        "draft_model_id": DRAFT_ID,
        "target_model_id": target_id,
        "device": device,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else "Apple GPU",
        "dtype": str(dtype).replace("torch.", ""),
        "repetitions": REPETITIONS,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        "summary": summary,
        "measurements": measurements,
    }
    output_path = results_dir / "latency_and_memory.json"
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    print("\nMode              memory   first token   between tokens   longest wait")
    for name, s in summary.items():
        print(f"{name:16s} {s['peak_memory_gb']:4.2f} GB {s['first_token_ms']:9.0f} ms "
              f"{s['between_tokens_ms']:13.0f} ms {s['longest_wait_ms']:11.0f} ms")
    print(f"\nSaved results to {output_path}")


if __name__ == "__main__":
    main()
