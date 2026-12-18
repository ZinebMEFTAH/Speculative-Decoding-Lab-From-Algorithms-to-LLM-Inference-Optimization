# Speculative Sampling — Version 2 Specification

Status: implemented in `src/speculative_sampling.py`.

## 0. Scope and goal

Version 2 adds **sampling** to speculative decoding. Version 1
(`classic_speculative_decoding_v1.md`) only handles greedy decoding, where every
token is the most likely one. With sampling, every token is drawn at random from
the model's probabilities, so the same prompt can give different texts.

Same models as V1: draft `Qwen/Qwen3-0.6B-Base`, target `Qwen/Qwen3-1.7B-Base`.

**Goal:** the generated text must follow **exactly the same probability
distribution** as normal sampling with the target model alone. The draft model
only changes the speed, never the distribution.

We can no longer compare token IDs with a saved reference, because two sampled
texts are normally different. Correctness is checked with statistics instead (§4).

### Notation

Same as V1, plus:

| Symbol | Meaning |
|---|---|
| `T` | Temperature, `T > 0`. Logits are divided by `T` before softmax. |
| `q_j` | Draft probabilities for position `j` (a vector over the vocabulary). |
| `p_j` | Target probabilities for position `j`, from the verification pass. |
| `p(x)` | Probability of token `x` in `p`. |
| `u` | A random number drawn uniformly between 0 and 1. |

---

## 1. Algorithm

The loop is the same as V1 (§1.2 of V1). Only steps B and D change.

**Step B — Draft (draft model, sampling).**
For `j = 1 … k`, compute `q_j` from the draft logits and **sample** `d_j` from
`q_j`. Keep every `q_j`, because step D needs them.

**Step C — Verify (target model, one forward pass).** Unchanged. It gives the
logits for `p_1 … p_{k+1}`, with the same alignment as V1 §2.

**Step D — Accept or reject, left to right.**

```
for j = 1 … k:
    draw u
    if u < min(1, p_j(d_j) / q_j(d_j)):
        accept d_j
    else:
        sample a new token from  normalize(max(0, p_j − q_j))
        append it, discard d_{j+1} … d_k, end this iteration
if all k draft tokens were accepted:
    sample the bonus token from p_{k+1}
```

The stopping rules for EOS and `max_new_tokens` are the same as V1 (§3.4, §3.5).

### 1.1 Why this works

- If the draft gives a token **less** probability than the target
  (`q(x) ≤ p(x)`), it is always accepted.
- If the draft gives it **more** (`q(x) > p(x)`), it is accepted only part of the
  time, with probability `p(x) / q(x)`.
- When a token is rejected, the replacement comes from `max(0, p − q)`: exactly
  the probability the draft "missed".

Added together, each token comes out with probability exactly `p(x)`. This is the
result proved in the speculative sampling papers (Leviathan et al., 2023; Chen et
al., 2023). §4.2 checks it numerically.

### 1.2 Example

Vocabulary of 3 tokens `{A, B, C}`:

| | A | B | C |
|---|---|---|---|
| Target `p` | 0.5 | 0.3 | 0.2 |
| Draft `q` | 0.2 | 0.6 | 0.2 |

- Draft samples `A`: `q(A) ≤ p(A)`, always accepted.
- Draft samples `B`: accepted with probability `0.3 / 0.6 = 0.5`.
- If `B` is rejected: `max(0, p − q) = (0.3, 0, 0)`, so the replacement is always `A`.

Final chance of each token:
`A = 0.2 + 0.6 × 0.5 = 0.5`, `B = 0.6 × 0.5 = 0.3`, `C = 0.2`. That is exactly `p`.

### 1.3 Statistics

Same per-iteration statistics as V1 (§1.4). `accepted` now counts draft tokens
accepted by the random test.

---

## 2. Details

1. **Temperature.** Divide the logits by `T`, then softmax, for both models with
   the same `T`. `T = 0` means greedy decoding: use V1 instead.
2. **Precision.** Compute the probabilities in float32, even when the models run
   in float16, so small probabilities are not rounded to zero.
3. **Empty residual.** If `max(0, p − q)` is all zeros (possible when `p` and `q`
   are equal up to rounding), sample from `p` instead.
4. **KV caches.** Same as V1 §5.4. After a rejection, the replacement token is
   committed like the V1 correction token, and rejected tokens are cropped.
5. **Randomness.** All random draws use one `torch.Generator` with a fixed seed,
   on the same device as the model (decision C2). The same seed gives the same
   output on the same machine, but not necessarily on another type of GPU.

**Out of scope for V2:** top-k, top-p, repetition penalty, batching, tree
verification.

---

## 3. Edge cases

V1's edge cases (§3) still apply. New ones:

| Case | Expected |
|---|---|
| `p = q` | Every draft token is accepted. |
| Draft token with `p(d_j) = 0` | Always rejected. The replacement comes from the residual. |
| Draft samples EOS | Accepted or rejected like any token. If accepted, generation stops. |
| Replacement or bonus token is EOS | Appended, then generation stops. |

---

## 4. Correctness test plan

### 4.1 Design for testability

Like V1, the acceptance step is a **pure function**: it receives `q_1 … q_k`,
`p_1 … p_{k+1}`, the draft tokens and the random generator, and returns the
tokens to append. No model needed.

### 4.2 Unit tests (no models)

| Test | Expected |
|---|---|
| `p = q` | Always accepts all draft tokens. |
| `p(d_1) = 0` | Always rejects `d_1`. |
| Residual | Matches `normalize(max(0, p − q))` on a hand-made example. |
| Empty residual | Falls back to sampling from `p`. |
| Same seed twice | Same output. |
| **Distribution of one step** | Over many runs with the §1.2 example, the frequency of each output token is close to `p` (decision C3). |

### 4.3 End-to-end tests (fake models)

Tiny fake draft and target models with known probabilities over a small
vocabulary. Run speculative sampling many times and count each pair of first two
generated tokens. The frequencies must match the target's exact probabilities
within the margin in C3, for `K = 1` and `K = 4`.

The V1 checks on output length, EOS and draft budget also run with sampling.

### 4.4 Real models

Exact comparison is not possible. Instead:

- Sample the **first new token** many times with speculative sampling, and compare
  the frequencies with the target's own probabilities for that token (decision C3),
  for both temperatures.
- In the same runs, compare the share of accepted guesses with its exact value, the
  sum of `min(p(x), q(x))` over all tokens. They must be within the same margin. This
  is the stronger check when the two models are close: even the draft's own
  frequencies could then pass the first one.
- With a temperature near 0, the output must equal the greedy baseline.
- Check that the outputs are readable text and that the statistics (§1.3) look
  sensible.

---

## 5. Success criteria

1. All tests in §4.2 and §4.3 pass.
2. The real-model comparison in §4.4 stays within the margin in C3.
3. V1 behaviour is unchanged, and all V1 tests still pass.
4. The output never exceeds `max_new_tokens`, and EOS stops generation.
5. The same seed gives the same output on the same machine.

---

## 6. Decisions

- **C1 — Temperatures.** Test `T = 0.7` and `T = 1.0`.
- **C2 — Random draws.** On the same device as the model, with one seeded
  `torch.Generator`. This avoids copying the probabilities to the CPU at every step.
- **C3 — Statistical check.** A simple maximum difference between the measured and
  expected frequency of each token:

  | Test | Runs | Maximum difference |
  |---|---|---|
  | One step (§4.2) | 100,000 | 1% |
  | Fake models (§4.3) | 20,000 | 2% |
  | Real models (§4.4) | 2,000 | 5% |

  Fewer runs give noisier frequencies, so the margin is wider. Each margin is at
  least 4 standard deviations, so a correct algorithm should not fail by chance.
- **C4 — Benchmark.** Compare with Hugging Face assisted generation with sampling,
  like in V1.
- **C5 — Code layout.** A new file, `src/speculative_sampling.py`. It imports the
  shared pieces (forward pass, cache cropping, stopping rules) from
  `src/speculative_greedy.py`, which keeps its behaviour.
