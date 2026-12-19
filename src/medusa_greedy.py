"""Greedy generation with Medusa heads: one guess per head, no tree.

Follows docs/medusa_v1.md (§3). The target checks the guesses and makes the next ones
in the same pass. Only tokens chosen by the target's own head are kept, so the output
must match ordinary greedy decoding, even with untrained heads.

Usage (from the speculative-decoding-lab folder):
    python src/medusa_greedy.py                                                # untrained heads
    python src/medusa_greedy.py --heads checkpoints/medusa_heads.safetensors   # trained heads
"""

import argparse
import json

import torch

from medusa_heads import MedusaHeads
from speculative_greedy import (
    MAX_NEW_TOKENS,
    RESULTS_DIR,
    TARGET_ID,
    accept_draft_tokens,
    cache_length,
    crop_cache,
    eos_id_set,
    stop_reason,
)

NUM_HEADS = 4


def read_tokens(target_model, cache, new_tokens, device):
    """Run the target's layers on the tokens not cached yet. Returns (hidden states, cache)."""
    input_ids = torch.tensor([new_tokens], device=device)
    out = target_model.model(input_ids=input_ids, past_key_values=cache, use_cache=True)
    return out.last_hidden_state[0], out.past_key_values


@torch.no_grad()
def medusa_generate(target_model, heads, prompt_ids, max_new_tokens, eos_ids, device="cpu"):
    """Greedy decoding with Medusa heads. Returns (generated token IDs, per-run stats)."""
    if max_new_tokens < 1 or not prompt_ids:
        raise ValueError("need max_new_tokens >= 1 and a non-empty prompt")
    lm_head = target_model.lm_head

    # First run: only the prompt, so there is nothing to check yet.
    hidden, cache = read_tokens(target_model, None, prompt_ids, device)
    token = int(lm_head(hidden[-1]).argmax())
    last_hidden = hidden[-1]  # the position that predicted the last token
    sequence = list(prompt_ids) + [token]
    generated = [token]
    reason = stop_reason(token, 1, max_new_tokens, eos_ids)
    stats = [{"planned_k": 0, "drafted": 0, "accepted": 0, "appended": 1,
              "mismatch": False, "stopped": bool(reason), "stop_reason": reason}]

    while not stats[-1]["stopped"]:
        guesses = heads(last_hidden, lm_head).argmax(dim=-1).tolist()
        guesses = guesses[: max_new_tokens - len(generated)]

        # One run checks the guesses and gives the hidden state for the next ones.
        new_tokens = sequence[cache_length(cache):] + guesses
        hidden, cache = read_tokens(target_model, cache, new_tokens, device)
        target_preds = lm_head(hidden).argmax(dim=-1).tolist()
        result = accept_draft_tokens(
            guesses, target_preds, len(generated), max_new_tokens, eos_ids
        )
        last_hidden = hidden[result.accepted]
        sequence += result.appended
        generated += result.appended
        crop_cache(cache, len(sequence) - 1)

        stats.append({
            "planned_k": len(guesses),
            "drafted": len(guesses),
            "accepted": result.accepted,
            "appended": len(result.appended),
            "mismatch": result.mismatch,
            "stopped": result.stopped,
            "stop_reason": result.stop_reason,
        })
    return generated, stats


def main():
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    import transformers

    from baseline_greedy import pick_device

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--heads", help="trained heads file (default: untrained heads)")
    args = parser.parse_args()

    device, dtype = pick_device()
    print(f"Loading {TARGET_ID} on {device} ({dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(TARGET_ID)
    target_model = AutoModelForCausalLM.from_pretrained(TARGET_ID, dtype=dtype).to(device).eval()
    heads = MedusaHeads(target_model.config.hidden_size, NUM_HEADS)
    if args.heads:
        heads.load_state_dict(load_file(args.heads))
    heads.to(device, dtype)
    eos_ids = eos_id_set(GenerationConfig.from_pretrained(TARGET_ID).eos_token_id)
    baseline = json.loads((RESULTS_DIR / "baseline_greedy.json").read_text())

    results = []
    for reference in baseline["results"]:
        generated, stats = medusa_generate(
            target_model, heads, reference["input_token_ids"], MAX_NEW_TOKENS, eos_ids, device
        )
        drafted = sum(s["drafted"] for s in stats)
        accepted = sum(s["accepted"] for s in stats)
        print(f"\nPrompt: {reference['prompt']!r}\nContinuation: {tokenizer.decode(generated)!r}")
        same = generated == reference["generated_token_ids"]
        print(f"  runs={len(stats)}  guesses={drafted}  accepted={accepted}  same as baseline: {same}")
        results.append({
            "prompt": reference["prompt"],
            "generated_token_ids": generated,
            "matches_baseline": same,
            "iterations": stats,
        })

    report = {
        "target_model_id": TARGET_ID,
        "num_heads": NUM_HEADS,
        "trained_heads": bool(args.heads),
        "device": device,
        "dtype": str(dtype).replace("torch.", ""),
        "max_new_tokens": MAX_NEW_TOKENS,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        "results": results,
    }
    name = "generation_trained.json" if args.heads else "generation_untrained.json"
    output_path = RESULTS_DIR / "medusa" / name
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nSaved results to {output_path}")


if __name__ == "__main__":
    main()
