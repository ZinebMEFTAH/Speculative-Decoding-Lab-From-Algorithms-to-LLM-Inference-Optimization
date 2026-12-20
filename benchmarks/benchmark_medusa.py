"""Speed benchmark for Medusa: normal greedy vs. ours K=4 vs. Hugging Face K=4 vs. Medusa.

Same method as benchmark_v1.py: 3 prompts, 32 new tokens, one warm-up pass, then
6 shuffled repetitions. Every output must match baseline_greedy.json. The share of
accepted guesses is measured once per prompt during the warm-up (greedy, so it is
the same every run).

Usage (from the speculative-decoding-lab folder):
    python benchmarks/benchmark_medusa.py --heads checkpoints/medusa_heads.safetensors

Run src/baseline_greedy.py first. The heads only work with Qwen3-1.7B-Base.
"""

import argparse
import json
import platform
import random
import statistics

import torch
import transformers
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from benchmark_v1 import CONFIGS, REPETITIONS, SEED, check_output, make_runner, summarize, timed
from baseline_greedy import PROMPTS, pick_device
from medusa_greedy import NUM_HEADS, medusa_generate
from medusa_heads import MedusaHeads
from speculative_greedy import (
    DRAFT_ID,
    MAX_NEW_TOKENS,
    RESULTS_DIR,
    TARGET_ID,
    eos_id_set,
    speculative_generate,
)

# K=1 is left out: it was never faster than K=4.
MODES = ["target_greedy", "speculative_k4", "hf_assisted_k4", "medusa"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--heads", default="checkpoints/medusa_heads.safetensors")
    args = parser.parse_args()

    device, dtype = pick_device()
    baseline = json.loads((RESULTS_DIR / "baseline_greedy.json").read_text())
    if baseline["model_id"] != TARGET_ID:
        raise SystemExit(f"baseline_greedy.json is for {baseline['model_id']}, not {TARGET_ID}")
    expected = {r["prompt"]: r["generated_token_ids"] for r in baseline["results"]}

    print(f"Loading {TARGET_ID}, {DRAFT_ID} and the heads on {device} ({dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(TARGET_ID)
    target_model = AutoModelForCausalLM.from_pretrained(TARGET_ID, dtype=dtype).to(device).eval()
    draft_model = AutoModelForCausalLM.from_pretrained(DRAFT_ID, dtype=dtype).to(device).eval()
    heads = MedusaHeads(target_model.config.hidden_size, NUM_HEADS)
    heads.load_state_dict(load_file(args.heads))
    heads.to(device, dtype)
    eos_ids = eos_id_set(GenerationConfig.from_pretrained(TARGET_ID).eos_token_id)

    # Each runner returns (generated IDs, per-run stats or None).
    runners = {}
    for config in CONFIGS:
        if config["name"] in ("target_greedy", "hf_assisted_k4"):
            run = make_runner(config, tokenizer, draft_model, target_model, eos_ids, device)
            runners[config["name"]] = lambda p, run=run: (run(p), None)
    runners["speculative_k4"] = lambda p: speculative_generate(
        draft_model, target_model, tokenizer(p)["input_ids"], 4, MAX_NEW_TOKENS, eos_ids, device
    )
    runners["medusa"] = lambda p: medusa_generate(
        target_model, heads, tokenizer(p)["input_ids"], MAX_NEW_TOKENS, eos_ids, device
    )

    print("\nWarm-up...")
    acceptance = {}
    for mode in MODES:
        for prompt in PROMPTS:
            (generated, stats), _ = timed(runners[mode], prompt)
            check_output(mode, prompt, generated, expected[prompt])
            if stats:
                acceptance.setdefault(mode, {})[prompt] = {
                    "target_runs": len(stats),
                    "drafted": sum(s["drafted"] for s in stats),
                    "accepted": sum(s["accepted"] for s in stats),
                }

    rng = random.Random(SEED)
    jobs = [(mode, i) for mode in MODES for i in range(len(PROMPTS))]
    measurements = []
    for repetition in range(1, REPETITIONS + 1):
        print(f"Repetition {repetition}/{REPETITIONS}")
        rng.shuffle(jobs)
        for mode, prompt_index in jobs:
            prompt = PROMPTS[prompt_index]
            (generated, _), elapsed = timed(runners[mode], prompt)
            check_output(mode, prompt, generated, expected[prompt])
            measurements.append({
                "config": mode,
                "prompt_id": prompt_index,
                "prompt": prompt,
                "repetition": repetition,
                "output_tokens": len(generated),
                "elapsed_s": elapsed,
                "tokens_per_s": len(generated) / elapsed,
            })

    summary = {}
    for mode in MODES:
        rows = [m for m in measurements if m["config"] == mode]
        summary[mode] = {
            "overall": summarize(rows),
            "per_prompt": {
                str(i): summarize([m for m in rows if m["prompt_id"] == i])
                for i in range(len(PROMPTS))
            },
        }

    print("\nMedian seconds for 32 tokens (France / code / story), accepted guesses")
    for mode, s in summary.items():
        per_prompt = " / ".join(f"{p['median_latency_s']:.2f}" for p in s["per_prompt"].values())
        accepted = ""
        if mode in acceptance:
            drafted = sum(a["drafted"] for a in acceptance[mode].values())
            accepted = f"{sum(a['accepted'] for a in acceptance[mode].values()) / drafted:.0%}"
        print(f"{mode:16s} {s['overall']['median_latency_s']:.2f}  ({per_prompt})  {accepted}")

    report = {
        "target_model_id": TARGET_ID,
        "draft_model_id": DRAFT_ID,
        "heads_file": args.heads,
        "num_heads": NUM_HEADS,
        "device": device,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else "Apple GPU",
        "dtype": str(dtype).replace("torch.", ""),
        "max_new_tokens": MAX_NEW_TOKENS,
        "prompts": PROMPTS,
        "repetitions": REPETITIONS,
        "run_order": f"shuffled in each repetition, seed {SEED}",
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "all_outputs_match_baseline": True,
        "acceptance": acceptance,
        "summary": summary,
        "measurements": measurements,
    }
    output_path = RESULTS_DIR / "medusa" / "benchmark_medusa.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nSaved results to {output_path}")


if __name__ == "__main__":
    main()
