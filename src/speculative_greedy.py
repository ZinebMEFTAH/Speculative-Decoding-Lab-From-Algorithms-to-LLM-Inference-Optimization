"""Version 1: classic speculative decoding with greedy decoding.

Follows docs/classic_speculative_decoding_v1.md. The draft model proposes up
to K tokens, the target checks them all in one forward pass, and we keep only
tokens equal to the target's argmax, so the output must match ordinary greedy
decoding with the target.

The target reuses its KV cache across rounds: the cache always holds the
committed sequence except its final token, and is cropped after each round so
rejected draft tokens never stay in it. The draft model still recomputes its
full context every step (no draft cache yet).

Usage (from the speculative-decoding-lab folder):
    python src/speculative_greedy.py --k 4
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import torch

DRAFT_ID = "Qwen/Qwen3-0.6B-Base"
TARGET_ID = "Qwen/Qwen3-1.7B-Base"
MAX_NEW_TOKENS = 32

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


@dataclass
class AcceptResult:
    """Outcome of checking one round of draft tokens against the target."""
    appended: list
    accepted: int
    mismatch: bool
    stopped: bool
    stop_reason: str  # "eos", "max_new_tokens", or "" if not stopped


def eos_id_set(eos_token_id):
    """Turn generation_config.eos_token_id (int or list) into a set (decision A3).

    Raises an error if no valid EOS ID is configured, since we could not
    reproduce the baseline's stopping behavior without it.
    """
    ids = eos_token_id if isinstance(eos_token_id, list) else [eos_token_id]
    if not ids or any(not isinstance(i, int) for i in ids):
        raise ValueError(
            f"Target generation_config.eos_token_id is missing or invalid: {eos_token_id!r}. "
            "Cannot define the stopping token IDs."
        )
    return set(ids)


def stop_reason(token, num_generated, max_new_tokens, eos_ids):
    """Why generation must stop after appending `token`, or "" to continue."""
    if token in eos_ids:
        return "eos"
    if num_generated >= max_new_tokens:
        return "max_new_tokens"
    return ""


def accept_draft_tokens(draft, target_preds, num_generated, max_new_tokens, eos_ids):
    """Acceptance logic (spec §1.2 Step D). Pure function, no model needed.

    draft:         d_1 ... d_k
    target_preds:  t_1 ... t_{k+1}  (target argmax after x, d_1, ..., d_k)
    num_generated: G, tokens generated before this round
    """
    if len(target_preds) != len(draft) + 1:
        raise ValueError("target_preds must have exactly len(draft) + 1 tokens")

    appended = []
    accepted = 0
    for d, t in zip(draft, target_preds):
        mismatch = d != t
        if mismatch:
            appended.append(t)  # target's correction
        else:
            appended.append(d)
            accepted += 1

        reason = stop_reason(appended[-1], num_generated + len(appended), max_new_tokens, eos_ids)
        if reason:
            return AcceptResult(appended, accepted, mismatch, True, reason)
        if mismatch:
            # Later draft tokens were built on the wrong token: discard them.
            return AcceptResult(appended, accepted, True, False, "")

    # All draft tokens accepted and still room left: add the bonus token.
    appended.append(target_preds[-1])
    reason = stop_reason(appended[-1], num_generated + len(appended), max_new_tokens, eos_ids)
    return AcceptResult(appended, accepted, False, bool(reason), reason)


def aligned_predictions(logits, n, k):
    """Target argmax t_1 ... t_{k+1} from logits of shape [n + k, vocab] (spec §2).

    Logits at position i predict the token at position i + 1, so d_j is
    checked by row n + j - 2 and the bonus token comes from row n + k - 1.
    """
    return logits[n - 1 : n + k].argmax(dim=-1).tolist()


def model_logits(model, token_ids, device):
    """Full forward pass without cache. Returns logits of shape [len(token_ids), vocab]."""
    input_ids = torch.tensor([token_ids], device=device)
    with torch.no_grad():
        return model(input_ids=input_ids, use_cache=False).logits[0]


def draft_tokens(draft_model, sequence, planned_k, eos_ids, device):
    """Draft model proposes up to planned_k greedy tokens, stopping after EOS."""
    proposals = []
    for _ in range(planned_k):
        logits = model_logits(draft_model, sequence + proposals, device)
        token = int(logits[-1].argmax())
        proposals.append(token)
        if token in eos_ids:
            break
    return proposals


def crop_cache(cache, keep):
    """Crop `cache` to its first `keep` tokens.

    In the installed Transformers version, DynamicCache.crop takes a negative
    number: the count of tokens to remove from the end.
    """
    remove = cache.get_seq_length() - keep
    if remove > 0:
        cache.crop(-remove)


def verify_and_commit(target_model, cache, sequence, draft, num_generated, max_new_tokens,
                      eos_ids, device):
    """One target verification pass using the KV cache, then acceptance.

    Before: `cache` holds sequence[:-1] (or is None before the first round).
    The target is fed only the uncached tokens: in steady state the final
    context token plus the draft tokens. After acceptance the cache is cropped
    back to new_sequence[:-1], which drops every rejected draft token (and any
    token after the committed prefix). Returns (AcceptResult, cache).
    """
    cached = cache.get_seq_length() if cache is not None else 0
    new_tokens = sequence[cached:] + draft
    input_ids = torch.tensor([new_tokens], device=device)
    with torch.no_grad():
        out = target_model(input_ids=input_ids, past_key_values=cache, use_cache=True)
    cache = out.past_key_values

    # The logits cover positions cached ... len(sequence) + len(draft) - 1, so
    # shifting by `cached` keeps the same alignment rule as the full sequence.
    target_preds = aligned_predictions(out.logits[0], len(sequence) - cached, len(draft))
    result = accept_draft_tokens(draft, target_preds, num_generated, max_new_tokens, eos_ids)

    # Cache now holds sequence + draft. Keep only the committed prefix minus
    # its final token: the accepted draft tokens stay, the rest is removed.
    crop_cache(cache, len(sequence) + len(result.appended) - 1)
    return result, cache


def speculative_generate(draft_model, target_model, prompt_ids, k, max_new_tokens,
                         eos_ids, device="cpu"):
    """Run speculative greedy decoding. Returns (generated token IDs, per-iteration stats)."""
    if k < 1 or max_new_tokens < 1 or not prompt_ids:
        raise ValueError("need k >= 1, max_new_tokens >= 1 and a non-empty prompt")

    sequence = list(prompt_ids)
    generated = []
    stats = []
    cache = None  # target KV cache; created by the target on the first round
    stopped = False
    while not stopped:
        planned_k = min(k, max_new_tokens - len(generated))
        draft = draft_tokens(draft_model, sequence, planned_k, eos_ids, device)

        # One target forward pass over the uncached context plus all draft tokens.
        result, cache = verify_and_commit(
            target_model, cache, sequence, draft, len(generated), max_new_tokens, eos_ids, device
        )
        sequence += result.appended
        generated += result.appended
        stopped = result.stopped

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

    # Reuse the baseline's prompts and device choice so the runs are comparable.
    from baseline_greedy import PROMPTS, pick_device

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--k", type=int, default=4, help="max draft tokens per round")
    args = parser.parse_args()

    device, dtype = pick_device()
    print(f"Loading {DRAFT_ID} and {TARGET_ID} on {device} ({dtype})...")

    tokenizer = AutoTokenizer.from_pretrained(TARGET_ID)
    draft_model = AutoModelForCausalLM.from_pretrained(DRAFT_ID, dtype=dtype).to(device).eval()
    target_model = AutoModelForCausalLM.from_pretrained(TARGET_ID, dtype=dtype).to(device).eval()

    # Decision A3: the target's generation_config EOS IDs are the stopping set.
    eos_ids = eos_id_set(GenerationConfig.from_pretrained(TARGET_ID).eos_token_id)

    results = []
    for prompt in PROMPTS:
        input_ids = tokenizer(prompt)["input_ids"]
        generated, stats = speculative_generate(
            draft_model, target_model, input_ids, args.k, MAX_NEW_TOKENS, eos_ids, device
        )
        continuation = tokenizer.decode(generated, skip_special_tokens=True)

        drafted = sum(s["drafted"] for s in stats)
        accepted = sum(s["accepted"] for s in stats)
        print(f"\nPrompt: {prompt!r}\nContinuation: {continuation!r}")
        print(f"  iterations={len(stats)}  drafted={drafted}  accepted={accepted}  "
              f"generated={len(generated)}  stop_reason={stats[-1]['stop_reason']}")

        results.append({
            "prompt": prompt,
            "input_token_ids": input_ids,
            "generated_token_ids": generated,
            "generated_text": continuation,
            "iterations": stats,
        })

    report = {
        "draft_model_id": DRAFT_ID,
        "target_model_id": TARGET_ID,
        "device": device,
        "dtype": str(dtype).replace("torch.", ""),
        "k": args.k,
        "generation_config": {
            "do_sample": False,
            "max_new_tokens": MAX_NEW_TOKENS,
            "eos_token_ids": sorted(eos_ids),
            "target_kv_cache_across_rounds": True,
        },
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "results": results,
    }

    output_path = RESULTS_DIR / f"speculative_greedy_k{args.k}.json"
    RESULTS_DIR.mkdir(exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nSaved results to {output_path}")


if __name__ == "__main__":
    main()
