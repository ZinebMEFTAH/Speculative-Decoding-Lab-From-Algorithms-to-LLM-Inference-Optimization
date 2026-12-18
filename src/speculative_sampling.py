"""Version 2: speculative decoding with sampling.

Follows docs/speculative_sampling_v2.md. The draft model samples up to K tokens,
the target checks them in one forward pass, and each one is accepted with
probability min(1, p / q). The output follows the same distribution as normal
sampling with the target.

Usage (from the speculative-decoding-lab folder):
    python src/speculative_sampling.py --k 4 --temperature 0.7
"""

import argparse
import json

import torch

from speculative_greedy import (
    DRAFT_ID,
    MAX_NEW_TOKENS,
    RESULTS_DIR,
    TARGET_ID,
    AcceptResult,
    cache_length,
    crop_cache,
    eos_id_set,
    forward,
    stop_reason,
)


def probabilities(logits, temperature):
    """Softmax with temperature, in float32 so small probabilities don't become zero."""
    return torch.softmax(logits.float() / temperature, dim=-1)


def sample(probs, generator):
    return int(torch.multinomial(probs, 1, generator=generator))


def residual(p, q):
    """What the draft missed: max(0, p - q), normalized. Falls back to p if it is empty."""
    missed = (p - q).clamp(min=0)
    total = missed.sum()
    return missed / total if total > 0 else p


def accept_sampled_tokens(draft, q, p, num_generated, max_new_tokens, eos_ids, generator):
    """Acceptance step (spec §1, step D). No model needed.

    draft: d_1 ... d_k
    q:     draft probabilities, one row per draft token
    p:     target probabilities, one row per draft token plus one for the bonus
    """
    k = len(draft)
    if len(q) != k or len(p) != k + 1:
        raise ValueError("need one q row per draft token, and one more p row for the bonus")

    rows = torch.arange(k, device=p.device)
    ratios = p[rows, draft] / q[rows, draft]
    u = torch.rand(k, generator=generator, device=p.device)
    keep = (u < ratios).tolist()  # u is below 1, so a ratio above 1 always passes

    appended = []
    accepted = 0
    for j in range(k):
        rejected = not keep[j]
        if rejected:
            appended.append(sample(residual(p[j], q[j]), generator))
        else:
            appended.append(draft[j])
            accepted += 1

        reason = stop_reason(appended[-1], num_generated + len(appended), max_new_tokens, eos_ids)
        if reason or rejected:
            return AcceptResult(appended, accepted, rejected, bool(reason), reason)

    # Every draft token was accepted: the target gives one more for free.
    appended.append(sample(p[k], generator))
    reason = stop_reason(appended[-1], num_generated + len(appended), max_new_tokens, eos_ids)
    return AcceptResult(appended, accepted, False, bool(reason), reason)


def draft_samples(draft_model, cache, sequence, planned_k, temperature, eos_ids, generator, device):
    """Sample up to planned_k draft tokens, stopping after EOS. Returns (tokens, q, cache)."""
    tokens, q = [], []
    new_tokens = sequence[cache_length(cache):]
    for _ in range(planned_k):
        logits, cache = forward(draft_model, cache, new_tokens, device)
        probs = probabilities(logits[-1], temperature)
        token = sample(probs, generator)
        tokens.append(token)
        q.append(probs)
        if token in eos_ids:
            break
        new_tokens = [token]
    return tokens, torch.stack(q), cache


def speculative_sample(draft_model, target_model, prompt_ids, k, max_new_tokens, eos_ids,
                       temperature, generator, device="cpu", streamer=None):
    """Run speculative sampling. Returns (generated token IDs, per-iteration stats).

    Same loop as speculative_generate in V1. The generator must be on `device`.
    """
    if k < 1 or max_new_tokens < 1 or not prompt_ids:
        raise ValueError("need k >= 1, max_new_tokens >= 1 and a non-empty prompt")
    if temperature <= 0:
        raise ValueError("temperature must be above 0 (use speculative_greedy.py for greedy)")
    if streamer:
        streamer.put(torch.tensor(prompt_ids))

    sequence = list(prompt_ids)
    generated = []
    stats = []
    draft_cache = None
    target_cache = None
    stopped = False
    while not stopped:
        planned_k = min(k, max_new_tokens - len(generated))
        draft, q, draft_cache = draft_samples(
            draft_model, draft_cache, sequence, planned_k, temperature, eos_ids, generator, device
        )

        # One target pass. The last k + 1 rows predict the draft tokens and the bonus.
        new_tokens = sequence[cache_length(target_cache):] + draft
        logits, target_cache = forward(target_model, target_cache, new_tokens, device)
        p = probabilities(logits[-(len(draft) + 1):], temperature)

        result = accept_sampled_tokens(
            draft, q, p, len(generated), max_new_tokens, eos_ids, generator
        )
        sequence += result.appended
        generated += result.appended
        stopped = result.stopped
        if streamer:
            streamer.put(torch.tensor(result.appended))

        # Forget the rejected tokens, like in V1.
        crop_cache(target_cache, len(sequence) - 1)
        crop_cache(draft_cache, len(sequence) - 1)

        stats.append({
            "planned_k": planned_k,
            "drafted": len(draft),
            "accepted": result.accepted,
            "appended": len(result.appended),
            "mismatch": result.mismatch,
            "stopped": result.stopped,
            "stop_reason": result.stop_reason,
        })
    return generated, stats


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    import transformers

    from baseline_greedy import PROMPTS, pick_device

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--k", type=int, default=4, help="max draft tokens per round")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    # Load the target first, like the benchmark (much faster on the 8 GB Mac).
    device, dtype = pick_device()
    print(f"Loading {TARGET_ID} and {DRAFT_ID} on {device} ({dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(TARGET_ID)
    target_model = AutoModelForCausalLM.from_pretrained(TARGET_ID, dtype=dtype).to(device).eval()
    draft_model = AutoModelForCausalLM.from_pretrained(DRAFT_ID, dtype=dtype).to(device).eval()
    eos_ids = eos_id_set(GenerationConfig.from_pretrained(TARGET_ID).eos_token_id)
    generator = torch.Generator(device).manual_seed(args.seed)

    results = []
    for prompt in PROMPTS:
        input_ids = tokenizer(prompt)["input_ids"]
        generated, stats = speculative_sample(
            draft_model, target_model, input_ids, args.k, MAX_NEW_TOKENS, eos_ids,
            args.temperature, generator, device
        )
        text = tokenizer.decode(generated, skip_special_tokens=True)
        drafted = sum(s["drafted"] for s in stats)
        accepted = sum(s["accepted"] for s in stats)
        print(f"\nPrompt: {prompt!r}\nContinuation: {text!r}")
        print(f"  iterations={len(stats)}  drafted={drafted}  accepted={accepted}  "
              f"generated={len(generated)}  stop_reason={stats[-1]['stop_reason']}")
        results.append({
            "prompt": prompt,
            "input_token_ids": input_ids,
            "generated_token_ids": generated,
            "generated_text": text,
            "iterations": stats,
        })

    report = {
        "draft_model_id": DRAFT_ID,
        "target_model_id": TARGET_ID,
        "device": device,
        "dtype": str(dtype).replace("torch.", ""),
        "k": args.k,
        "temperature": args.temperature,
        "seed": args.seed,
        "max_new_tokens": MAX_NEW_TOKENS,
        "eos_token_ids": sorted(eos_ids),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        "results": results,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    output_path = RESULTS_DIR / f"speculative_sampling_k{args.k}_t{args.temperature}.json"
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nSaved results to {output_path}")


if __name__ == "__main__":
    main()
