# Medusa Heads — Version 1 Specification

Status: specification only. No implementation yet.

## 0. Scope and goal

In the first two versions, a separate draft model proposes the tokens. The benchmark
showed its weakness: on a T4, one draft step costs almost as much as one target step.

Medusa (Cai et al., 2024) removes the draft model. Small extra **heads** on the target
model guess several tokens ahead, in the same forward pass.

**Goal:** train a few heads on a frozen `Qwen/Qwen3-1.7B-Base`, use them to propose
tokens with greedy decoding, and still produce **exactly the same tokens** as the
target alone.

This is a learning experiment, not a full reproduction of Medusa. What differs from
the paper is listed in §5.

### Notation

| Symbol | Meaning |
|---|---|
| `x[i]` | Token at position `i`. |
| `h[i]` | Last hidden state of the target at position `i` (just before its output head). |
| `LM` | The target's original output head. `LM(h[i])` predicts `x[i + 1]`. |
| `M` | Number of extra heads. |
| `head_m` | Extra head `m = 1 … M`. `head_m(h[i])` predicts `x[i + 1 + m]`. |

---

## 1. The heads

Each head is one small layer added to the hidden state, followed by the target's own
frozen output head:

```
head_m(h) = LM( h + SiLU(W_m h + b_m) )
```

- Only `W_m` and `b_m` are trained: about 4.2 million numbers per head, or 34 MB for 4
  heads in float16.
- `W_m` and `b_m` start at zero, so at first every head gives the same prediction as
  the original head. Training then teaches each one to look further ahead.

The paper also gives each head its own trained copy of `LM`. Here that would be 311
million numbers per head, 2.5 GB for 4 heads, so I share the frozen one.

---

## 2. Training

1. **Freeze the target.** It only computes `h`, without gradients.
2. **Targets.** For each position `i`, `head_m` must predict `x[i + 1 + m]`. The last
   positions of a sequence, which have no such token, are ignored.

   Example with `The cat is sleeping on the mat`:

   | Position | `LM` | `head_1` | `head_2` | `head_3` |
   |---|---|---|---|---|
   | The | cat | is | sleeping | on |
   | cat | is | sleeping | on | the |
   | is | sleeping | on | the | mat |
   | sleeping | on | the | mat | (ignored) |

3. **Loss.** Cross-entropy for each head, added together with a smaller weight for
   further heads: `0.8^m`, as in the paper.
4. **Tracking.** Training loss, plus loss and accuracy per head on text kept aside for
   validation. Accuracy is the share of positions where the head's top token is right.
5. **Saving.** Only the heads are saved, with the configuration and the training log.

---

## 3. Generation

Greedy only, one guess per head, no tree.

**First run.** The target reads the prompt. At the last position, `LM` gives the next
token `t`, which is always correct, and the heads give the guesses `g_1 … g_M`.
Append `t`.

**Each following run.**

1. The target reads `t, g_1 … g_M`, reusing its KV cache.
2. `LM` gives its own prediction after each of these tokens. Accept or correct the
   guesses exactly like V1 (`accept_draft_tokens`).
3. The last appended token (correction or bonus) becomes the new `t`. The new guesses
   come from the heads at the **last accepted position**, the one that predicted `t`.
4. Crop the cache like V1: keep everything except the last appended token.

The stopping rules, the limit on the number of guesses near `max_new_tokens`, and the
per-iteration statistics are the same as V1.

**Key property:** only tokens chosen by `LM` are kept. Bad heads make it slower, but
they never change the text.

---

## 4. Test plan

**Training tests (tiny models):**

| Test | Expected |
|---|---|
| Target positions | Matches the table in §2 on a hand-made sequence. |
| Untrained heads | Same predictions as `LM`. |
| Frozen target | Its weights are identical before and after training. |
| Trainable heads | Their weights change, and the loss goes down on a tiny repeated text. |

**Generation tests (fake models):** the output equals the target's own greedy output
with perfect heads, always-wrong heads and sometimes-wrong heads. Also EOS, length
limits, and no rejected token left in the cache.

**Real model:**
- With **untrained** heads, the output equals `results/baseline_greedy.json`.
- With **trained** heads, it still does, and more guesses are accepted.

**Benchmark:** the same prompts and method as V1, compared with normal generation, our
K=4 speculative decoding and Hugging Face assisted generation. It also records the
share of accepted guesses.

---

## 5. Differences from the paper

| | Paper | Here |
|---|---|---|
| Output layer of each head | Own trained copy | Shared with the target, frozen |
| Guesses | A tree with several candidates per head | One candidate per head |
| Acceptance | Exact or "typical" (close enough) | Exact only |
| Model and data | Chat models, 7B and larger | A 1.7B base model, small dataset |

The tree is a possible version 2.

---

## 6. Success criteria

1. All tests in §4 pass.
2. Validation accuracy of every head is higher after training than before.
3. The output equals the greedy baseline on the 3 prompts, with untrained and trained
   heads.
4. The target's weights never change.
5. The benchmark is reported as measured, whether Medusa is faster or not.

---

## 7. Decisions

- **D1 — Number of heads.** `M = 4`, to match `K = 4` in the other benchmarks.
- **D2 — Datasets.** Plain text and Python code, half each, because the test prompts
  include both:
  - **WikiText-2** (`Salesforce/wikitext`): Wikipedia articles, CC BY-SA. Its spaced-out
    punctuation (`word , word`) is put back to normal first.
  - **GitHub Code** (`codeparrot/github-code`): only Python files from MIT-licensed
    repositories, read from one data file.

  Files that contain "fibonacci" are removed, so the heads cannot memorize the code
  prompt. Validation uses WikiText's own validation articles and separate GitHub
  repositories. Accuracy is reported separately for text and code.
- **D3 — Training size.** Start with about 1 million tokens. Add more only if the
  validation accuracy is still improving.
- **D4 — Trained heads.** Not stored in the GitHub repo. They can be published later on
  the Hugging Face Hub, with their configuration and limits.
- **D5 — Code layout.** Three files: `src/medusa_heads.py` (the heads),
  `src/train_medusa.py` (training) and `src/medusa_greedy.py` (generation). The
  generation reuses the shared pieces of `src/speculative_greedy.py`.
