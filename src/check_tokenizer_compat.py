"""Tokenizer compatibility check between the draft and target models.

Speculative decoding compares token IDs directly, so both models must use the
same token-to-ID mapping. This script downloads only tokenizers and configs
(no model weights) and prints a PASS/FAIL report.

Usage (from the speculative-decoding-lab folder):
    python src/check_tokenizer_compat.py
"""

import sys

from transformers import AutoConfig, AutoTokenizer, GenerationConfig

DRAFT_ID = "Qwen/Qwen3-0.6B-Base"
TARGET_ID = "Qwen/Qwen3-1.7B-Base"

# Same three prompts as the baseline (src/baseline_greedy.py).
PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "Once upon a time, in a small village,",
]

results = []


def check(name, passed, detail=""):
    results.append(passed)
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))


def info(name, detail):
    print(f"[INFO] {name} — {detail}")


def main():
    draft_tok = AutoTokenizer.from_pretrained(DRAFT_ID)
    target_tok = AutoTokenizer.from_pretrained(TARGET_ID)

    # 1. Complete token-to-ID mapping (including added/special tokens).
    draft_vocab = draft_tok.get_vocab()
    target_vocab = target_tok.get_vocab()
    only_draft = draft_vocab.keys() - target_vocab.keys()
    only_target = target_vocab.keys() - draft_vocab.keys()
    different_ids = [t for t in draft_vocab.keys() & target_vocab.keys()
                     if draft_vocab[t] != target_vocab[t]]
    check(
        "Token-to-ID mapping identical",
        not only_draft and not only_target and not different_ids,
        f"{len(draft_vocab)} tokens; only in draft: {len(only_draft)}, "
        f"only in target: {len(only_target)}, different IDs: {len(different_ids)}",
    )

    # 2. Special token IDs.
    for attr in ["eos_token_id", "pad_token_id", "bos_token_id", "unk_token_id"]:
        d, t = getattr(draft_tok, attr), getattr(target_tok, attr)
        check(f"Tokenizer {attr} identical", d == t, f"draft={d}, target={t}")
    check(
        "All special token IDs identical",
        sorted(draft_tok.all_special_ids) == sorted(target_tok.all_special_ids),
        f"{len(target_tok.all_special_ids)} special IDs",
    )

    # EOS IDs used for stopping (decision A3: target's generation_config).
    d_gen = GenerationConfig.from_pretrained(DRAFT_ID)
    t_gen = GenerationConfig.from_pretrained(TARGET_ID)
    check(
        "generation_config.eos_token_id identical",
        d_gen.eos_token_id == t_gen.eos_token_id,
        f"draft={d_gen.eos_token_id}, target={t_gen.eos_token_id}",
    )

    # 3. Prompt tokenization.
    for prompt in PROMPTS:
        d_ids = draft_tok(prompt)["input_ids"]
        t_ids = target_tok(prompt)["input_ids"]
        check(f"Input IDs identical for {prompt!r}", d_ids == t_ids, f"{t_ids}")

    # 4. Config vocabulary size vs tokenizer size (configs only, no weights).
    d_cfg = AutoConfig.from_pretrained(DRAFT_ID)
    t_cfg = AutoConfig.from_pretrained(TARGET_ID)
    check(
        "Config vocab_size identical (same logit dimension)",
        d_cfg.vocab_size == t_cfg.vocab_size,
        f"draft={d_cfg.vocab_size}, target={t_cfg.vocab_size}",
    )
    for name, cfg, tok in [("draft", d_cfg, draft_tok), ("target", t_cfg, target_tok)]:
        info(
            f"{name} config vocab_size vs tokenizer size",
            f"config={cfg.vocab_size}, tokenizer={len(tok)}, "
            f"difference={cfg.vocab_size - len(tok)}",
        )
        check(
            f"{name}: every tokenizer ID has a logit row",
            max(tok.get_vocab().values()) < cfg.vocab_size,
            f"highest token ID={max(tok.get_vocab().values())}",
        )

    passed = sum(results)
    print(f"\n{passed}/{len(results)} checks passed.")
    print("OVERALL: PASS" if all(results) else "OVERALL: FAIL")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
