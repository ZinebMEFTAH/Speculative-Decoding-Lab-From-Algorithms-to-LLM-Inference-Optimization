# Classic Speculative Decoding — Version 1 Specification

Status: implemented in `src/speculative_greedy.py`, with a KV cache for both models.

## 0. Scope and goal

Version 1 implements **classic speculative decoding with greedy decoding only**.

| Role   | Model                  |
|--------|------------------------|
| Draft  | `Qwen/Qwen3-0.6B-Base` |
| Target | `Qwen/Qwen3-1.7B-Base` |

**Goal:** produce *exactly the same generated token IDs* as ordinary greedy
decoding with the target model alone (the Milestone 1 baseline in
`results/baseline_greedy.json`), while letting the small draft model propose
tokens that the target only has to *check*.

Why this can work: in greedy decoding the target's output is fully determined
by "at every step, take the argmax of the target's logits". If we only ever
keep tokens that equal the target's argmax, the final sequence must be
identical to the target's own greedy output. The draft model only changes
*how many target forward passes* we need, never *which tokens* come out.

### Notation

| Symbol | Meaning |
|--------|---------|
| `x`    | Current sequence of token IDs: prompt + tokens generated so far. Length `n`. |
| `x[i]` | Token at position `i` (0-indexed). |
| `K`    | Maximum number of draft tokens per iteration. `K = 4`. |
| `k`    | Number of draft tokens actually proposed this iteration (`0 < k ≤ K`). |
| `d_1 … d_k` | Draft tokens proposed this iteration. |
| `t_1 … t_{k+1}` | Target's greedy predictions (argmax) for the positions after `x`, `d_1`, …, `d_k`. |
| `N`    | `max_new_tokens` (32, same as the baseline). |
| `G`    | Number of tokens generated so far (excluding the prompt). |
| `EOS`  | The set of stopping token IDs: the target's `generation_config.eos_token_id` (decision A3). "Is EOS" means "is in this set". |

---

## 1. Algorithm

### 1.1 Setup

1. Tokenize the prompt **once**, with the target tokenizer. The same token IDs
   are given to both models (see §5.5 on tokenizer compatibility).
2. `x ← prompt token IDs`, `G ← 0`, `generated ← []`.

### 1.2 One iteration

Repeat while generation is not finished:

**Step A — Decide how many tokens to draft.**
`remaining ← N − G`. Plan to draft `planned_k = min(K, remaining)` tokens,
with `K = 4` (decision A2). The actual number drafted, `k`, is `planned_k`
unless the draft stops early on EOS (Step B). So always `k ≤ planned_k ≤ N − G`.

**Step B — Draft (draft model, greedy).**
Starting from `x`, the draft model generates up to `planned_k` tokens one at a time,
each the argmax of its logits:

```
d_1 = argmax draft(x)
d_2 = argmax draft(x + [d_1])
...
d_k = argmax draft(x + [d_1 … d_{k-1}])
```

If the draft produces a token in the `EOS` set (the **target's** EOS IDs,
decision A3), drafting stops right after it (that EOS is included as the last
draft token, so `k` may be smaller than planned).

**Step C — Verify (target model, ONE forward pass).**
Run the target once on the concatenation

```
input = x + [d_1, d_2, …, d_k]        (length n + k)
```

and take the argmax of the logits at the last `k + 1` positions to get
`t_1 … t_{k+1}` (exact positions in §2).

**Step D — Accept / reject, left to right.**

```
for j = 1 … k:
    if d_j == t_j:
        accept d_j            (append to output)
        if d_j is EOS or output length reached N: stop everything
    else:
        append t_j instead    (the target's correction)
        discard d_{j+1} … d_k
        end this iteration
if all k draft tokens were accepted:
    append t_{k+1}            (the "bonus" token)
    — only if G < N after the accepted tokens
```

Every appended token updates `x`, `generated` and `G`.

**Step E — Check stopping.**
Stop if the last appended token is `EOS` or if `G == N`.
Otherwise start the next iteration from the new `x`.

**Step F — Record iteration statistics** (see §1.4).

### 1.3 Key property

Each iteration appends **at least 1** token (the correction or the bonus)
and **at most k + 1** tokens. So the loop always makes progress and always
terminates.

Every appended token is a target argmax for the *exact* prefix that precedes
it. That is the same rule ordinary greedy decoding follows, so the outputs
must be identical (up to numerical effects of different execution paths, see
decision A1 and §4.6).

### 1.4 Iteration statistics (decisions A4, B1, B5)

For every iteration, record one entry with:

| Field | Meaning |
|-------|---------|
| `planned_k` | Intended number of draft tokens: `min(K, N − G)` (decision B5). |
| `drafted` | Actual number of draft tokens proposed (`k`). Smaller than `planned_k` only if the draft produced EOS (decision B5). |
| `accepted` | Number of draft tokens accepted. |
| `appended` | Number of tokens appended to the output this iteration (accepted + correction or bonus, if any). |
| `mismatch` | `true` if a draft token was rejected in this iteration. |
| `stopped` | `true` if generation finished in this iteration. |
| `stop_reason` | `"eos"` or `"max_new_tokens"` when `stopped` is `true`; empty otherwise. |

**Storage (decision B1):**
- The list of per-iteration entries is saved **in the run's JSON results
  file, alongside the generated token IDs** of the same prompt.
- A **concise summary** is printed in the terminal.

These are **diagnostic statistics only**. They do not change the algorithm's
output. No timing or performance measurements are recorded in V1.

---

## 2. Logit alignment

A causal language model outputs one logit vector per input position.
**The logits at position `i` predict the token at position `i + 1`**
(they are computed from `x[0] … x[i]` only).

So, with the verification input `x + [d_1 … d_k]` of length `n + k`:

| Logits at position | Have seen        | Predict  | Used to check |
|--------------------|------------------|----------|---------------|
| `n − 1`            | `x`              | `t_1`    | `d_1`         |
| `n`                | `x, d_1`         | `t_2`    | `d_2`         |
| `n + j − 2`        | `x, d_1 … d_{j−1}` | `t_j`  | `d_j`         |
| `n + k − 2`        | `x, d_1 … d_{k−1}` | `t_k`  | `d_k`         |
| `n + k − 1` (last) | `x, d_1 … d_k`   | `t_{k+1}`| bonus token   |

General rule: **`d_j` is checked against `argmax(logits[n + j − 2])`**,
and the bonus token is `argmax(logits[n + k − 1])`.

Note that the logits at positions `0 … n − 2` (inside the prompt / earlier
output) are not used.

### Worked example

Prompt + generated so far: `x = [The, capital, of, France]`, so `n = 4`.
Draft proposes `k = 3`: `d = [is, Paris, .]`.

Target input (length 7):

| Position | 0   | 1       | 2  | 3      | 4  | 5     | 6 |
|----------|-----|---------|----|--------|----|-------|---|
| Token    | The | capital | of | France | is | Paris | . |

Target argmax per position (example values):

| Position | Argmax predicts next token | Compared with | Result |
|----------|----------------------------|---------------|--------|
| 3        | `is`                       | `d_1 = is`    | match → accept `is` |
| 4        | `Paris`                    | `d_2 = Paris` | match → accept `Paris` |
| 5        | `,`                        | `d_3 = .`     | mismatch → append `,`, stop |
| 6        | (not used — `d_3` rejected) | —            | — |

Tokens appended this iteration: `[is, Paris, ,]` (2 accepted + 1 correction).

If position 5 had predicted `.`, all 3 drafts would be accepted and the
bonus token would be `argmax(logits[6])`, giving 4 new tokens.

---

## 3. Edge cases

### 3.1 Mismatch at the first draft token
`d_1 ≠ t_1`. Append `t_1`, discard all of `d_1 … d_k`.
Result: 1 new token — exactly what ordinary greedy would have produced in one
step. No harm to correctness; only wasted draft work.

### 3.2 Mismatch partway through
`d_1 … d_{j−1}` match, `d_j ≠ t_j`. Append `d_1 … d_{j−1}`, then `t_j`.
Discard `d_{j+1} … d_k` (they were built on the wrong token `d_j`).
Result: `j` new tokens.

### 3.3 All draft tokens accepted
Append `d_1 … d_k`, then the bonus `t_{k+1}` from the last position —
**only if** `G < N` after the accepted tokens and the last accepted token is
not `EOS`. Result: `k + 1` new tokens (or `k` if the limit/EOS forbids the bonus).

### 3.4 End-of-sequence token
Decision A3: the target's configured `generation_config.eos_token_id` is the
**authoritative set** of stopping token IDs (it may contain more than one ID).
The draft model uses this **same set** to decide when to stop drafting. This
preserves the baseline's stopping behavior: the baseline uses
`model.generate`, which stops on these IDs and **keeps the EOS token** in the
output.
- If an **accepted draft token** is `EOS`: append it and stop. Any later
  draft tokens and the bonus token are ignored.
- If the **correction or bonus token** is `EOS`: append it and stop.
- The draft model stops drafting as soon as it produces `EOS` (§1.2 Step B).
- A draft `EOS` that is **rejected** is just a normal mismatch (§3.1/3.2).

### 3.5 Reaching `max_new_tokens`
The output must never exceed `N` new tokens.
- Drafting is limited to `planned_k = min(K, N − G)` (decision A2); the
  actual number drafted, `k`, satisfies `k ≤ planned_k`.
- Acceptance stops the moment `G == N`, even in the middle of the draft.
- The bonus token is skipped when the limit has been reached (`G == N`
  after accepting the drafts).

### 3.6 Drafting fewer than K tokens
`k < K` happens when:
- `N − G < K` (close to the length limit), or
- the draft model produced `EOS` before `K` tokens.

The algorithm is the same with any `k ≥ 1`: the verification input is
`x + [d_1 … d_k]` and the alignment rule in §2 uses this `k`.

---

## 4. Correctness test plan

### 4.1 Design for testability

Split the logic into two parts:

1. **Acceptance logic** — a pure function: given the draft tokens
   `d_1 … d_k`, the target predictions `t_1 … t_{k+1}`, the number of tokens
   already generated `G`, `N` and the EOS IDs, return the tokens to append
   and whether generation is finished. No model needed.
2. **Model glue** — drafting, running the target, extracting the right logits
   (§2), and the main loop.

### 4.2 Unit tests with controlled logits (no real models)

Use a tiny fake vocabulary (e.g. 10 tokens) and build target logit rows by
hand, where each row has its maximum at a chosen token ID.

These tests check the acceptance logic **on its own**. They may use
controlled, **hypothetical** draft proposals that the real drafting process
would never produce (for example more draft tokens than the remaining output
budget), to check that the acceptance logic still truncates correctly. Tests
marked *(hypothetical)* below are of this kind. The real drafting process is
checked separately in §4.4.

| Test | Setup | Expected |
|------|-------|----------|
| **First-token rejection** | `d = [3, 5, 7]`, target predicts `t = [4, …]` | Append `[4]` only |
| **Partial acceptance** | `d = [3, 5, 7]`, `t = [3, 5, 8, 9]` | Append `[3, 5, 8]` |
| **Full acceptance + bonus** | `d = [3, 5, 7]`, `t = [3, 5, 7, 2]` | Append `[3, 5, 7, 2]` |
| **Full acceptance, no room for bonus** | as above, `G = N − 3` | Append `[3, 5, 7]`, finished |
| **Length limit mid-draft** *(hypothetical)* | `d = [3, 5, 7]`, all match, `G = N − 2` | Append `[3, 5]`, finished |
| **Accepted EOS** | `d = [3, EOS, 7]`, `t = [3, EOS, 7, 2]` | Append `[3, EOS]`, finished |
| **EOS as correction** | `d = [3, 5]`, `t = [3, EOS, …]` | Append `[3, EOS]`, finished |
| **EOS as bonus** | `d = [3, 5]`, `t = [3, 5, EOS]` | Append `[3, 5, EOS]`, finished |
| **Rejected draft EOS** | `d = [3, EOS]`, `t = [3, 6, …]` | Append `[3, 6]`, not finished |
| **k = 1** | `d = [3]`, `t = [3, 4]` | Append `[3, 4]` |

### 4.3 Logit alignment test (no real models)

Build a fake target "logits" tensor of length `n + k` where the argmax at each
position is a known, distinct token. Check that the extraction picks the rows
at positions `n − 1 … n + k − 1` (§2) and not off-by-one neighbours.

### 4.4 End-to-end tests (fake models)

Replace both models with tiny deterministic fakes (e.g. "next token =
(last token + 1) mod V", with a deliberately wrong draft at chosen steps).
Check:
- The output equals the fake target's own greedy output.
- With a draft identical to the target: every iteration accepts all `k` and
  adds a bonus.
- With a draft that is always wrong: every iteration adds exactly 1 token.
- Output length is exactly `N` (when no EOS) for several `N` values,
  including `N < K`, `N = K`, `N = K + 1`, and `N = 1`.
- **Draft budget:** in every iteration, the actual drafting process never
  proposes more tokens than the remaining output budget:
  `drafted ≤ planned_k = min(K, N − G)` (checked with the statistics in §1.4).
- With a fake draft that emits EOS early, `drafted < planned_k` in that
  iteration.

### 4.5 Real-model equality test (main acceptance test)

Using the real draft and target models, the same 3 prompts, device, dtype and
settings as the baseline (`do_sample=False`, `max_new_tokens=32`):
- For each prompt, the speculative `generated_token_ids` must be **exactly
  equal** to those in `results/baseline_greedy.json`.
- Also check for `K = 1` (simplest case) before `K = 4`.

`results/baseline_greedy.json` is the **primary reference** (decision A1).

### 4.6 Diagnostic procedure for a mismatch (decision A1)

If the speculative output differs from the primary reference, do **not**
immediately treat it as an algorithm bug, and do **not** ignore it.
Investigate:

1. **Find the first differing position.** Note its index in the generated
   tokens, the baseline token, the speculative token, and the iteration in
   which it was produced (using the statistics from §1.4).
2. **Build a second reference (decision B2).** First try ordinary greedy
   generation with the same target model, prompts, device, dtype and
   settings, but with **`use_cache=False`** (every step recomputes the full
   sequence). It is a **diagnostic reference only**, not a replacement for
   the original baseline.

   The three outputs come from **three different execution paths**:

   | Output | Execution path |
   |--------|----------------|
   | Original baseline | Target with KV cache, one new token per forward pass. |
   | No-cache reference | Target without cache, full sequence recomputed every step. |
   | Speculative | Target KV cache reused across rounds (§5.4); each verification pass processes the final context token plus up to `K` draft tokens at once. |

   None of these paths is identical to another, so in float16 they can
   produce slightly different logits. Any difference between them must be
   **investigated, never assumed harmless** (§4.8).
3. **Compare the three outputs** (baseline, no-cache reference, speculative):

   | Situation | Likely meaning |
   |-----------|----------------|
   | Speculative = no-cache reference ≠ baseline | Evidence of a likely execution-path numerical difference (§4.8). Still to be investigated, not proof. |
   | Speculative ≠ both references | Unresolved. Check for a bug first: logit alignment (§2), acceptance logic, and target-cache cropping (§5.4). A numerical difference specific to the speculative path is also possible and must be investigated (step 4). |
   | All three equal | No discrepancy. |

4. **Look at the margin.** At the first differing position, compare the
   target's top-2 logits. A very small gap between the two best tokens
   supports the numerical explanation.

This diagnostic reference is a tool for investigation; it does not replace
the primary reference.

### 4.7 Diagnostic results file (decision B3)

A **separate diagnostic JSON file is created only when a mismatch occurs.**
It contains the relevant outputs and enough configuration to reproduce the
comparison:
- draft and target model IDs, device, dtype, `K`, and the generation settings
  (`do_sample`, `use_cache` of each path, `max_new_tokens`, EOS IDs);
- library versions;
- for each affected prompt: the prompt and its input token IDs, and the
  generated token IDs of the original baseline, the no-cache reference and
  the speculative run;
- the first differing position and the tokens there;
- the per-iteration statistics of the speculative run.

### 4.8 Reporting a mismatch (decision B4)

A mismatch is **never accepted silently**. Any difference from the original
cached baseline must be investigated with §4.6.

Every result is reported with **three separate statements**:

| Statement | Possible values |
|-----------|-----------------|
| Exact equality with the original baseline | yes / no |
| Agreement with the no-cache reference | yes / no / not checked |
| Algorithmic bug identified | yes / no / not yet determined |

Rules:
- Never claim exact baseline equality when it was not achieved.
- If the speculative output matches the no-cache reference but differs from
  the original baseline, record this as **evidence of a likely
  execution-path numerical difference** — not as proof, and not as exact
  baseline equality.
- Never declare an unresolved mismatch harmless.

---

## 5. Implementation constraints

1. **Greedy only.** Every model choice is `argmax`. No sampling, temperature,
   top-k/top-p, or probabilistic acceptance.
2. **Single sequence.** Batch size 1. No batching or padding logic.
3. **Correctness and clarity first.** Readable code over speed.
4. **KV cache.** Cache reuse is an **implementation optimization**
   only: it must not change any output. All algorithm and correctness
   requirements in this document still apply, and the target's verification
   is still logically one forward pass over `x + [d_1 … d_k]` (§1.2 Step C,
   §2).
   - **Target: KV cache reused across rounds.**
     - The target cache always represents the **committed sequence except its
       final token**. That final token (the last correction or bonus token,
       or the last prompt token at the start) is processed in the next round.
     - First round: no cache exists yet; the target processes the prompt plus
       the draft tokens and creates the cache.
     - Later rounds: the target is fed only the final context token plus the
       draft tokens `d_1 … d_k`, reusing the cache for everything before. The
       logit alignment of §2 is unchanged, shifted by the cache length.
     - After acceptance, the cache is **cropped** back to the new committed
       sequence minus its final token. Accepted draft tokens stay in the
       cache; **rejected draft tokens (and anything after them) are always
       removed.** This also applies when generation stops on EOS or
       `max_new_tokens`.
     - Implemented with the installed Transformers `DynamicCache`
       (`get_seq_length()`, and `crop()` with a negative argument = number of
       tokens to remove).
   - **Draft: KV cache reused across rounds.**
     - The first draft step of a round is fed only the committed tokens not
       cached yet: one after a rejection, two after a full acceptance (the
       last draft token was never fed to the draft model, plus the bonus).
     - The next steps are fed only the token just drafted.
     - After acceptance, the cache is cropped the same way as the target's, so
       rejected draft tokens are removed.
   - History: the first V1 implementation used no cache at all (the target
     ran a fresh full forward pass each round). Its results are archived in
     `results/archive/uncached_v1/`.
5. **Tokenizer / vocabulary compatibility must be verified before
   implementation.** Speculative decoding compares token IDs directly, so the
   two models must use the same token-ID mapping. Before writing the
   algorithm, check that:
   - both tokenizers produce identical IDs for the test prompts,
   - the vocabularies (token ↔ ID) are identical,
   - the special tokens (EOS, padding) have the same IDs,
   - the logit dimension of both models is the same (if not, decide how to
     handle extra unused rows).

   **Result: compatible.** Checked with `src/check_tokenizer_compat.py`
   (rerunnable; downloads tokenizers and configs only, no weights).
   **All 13 checks passed.**
   - Both tokenizers have identical token-to-ID mappings (151,669 tokens) and
     identical special tokens (14 special IDs).
   - The three test prompts produce identical input IDs with both tokenizers,
     matching the input IDs in `results/baseline_greedy.json`.
   - Both models have `vocab_size = 151936` (same logit dimension), while the
     tokenizer has 151,669 tokens.
   - EOS and padding IDs are both `151643` (tokenizer and
     `generation_config.eos_token_id`, for both models).

   **Note on the 267 extra logit rows** (IDs 151669–151935): both models share
   them, but no tokenizer token represents them. We do **not** assume they
   can never be selected during generation. If one is ever selected (by the
   draft or the target), we will investigate it when it occurs.
6. **Out of scope for V1:** Medusa, self-speculation, prompt lookup decoding,
   tree verification, sampling-based speculative decoding, batching,
   benchmarking/timing, and any other optimization.

---

## 6. Success criteria

The V1 implementation is considered correct when **all** of these hold:

1. All unit tests in §4.2 and §4.3 pass.
2. All fake-model end-to-end tests in §4.4 pass.
3. For all 3 baseline prompts, the speculative output's generated token IDs
   are **identical** to `results/baseline_greedy.json`, for `K = 1` and `K = 4`.
4. The output never exceeds `max_new_tokens`, and EOS handling matches the
   baseline.
5. The tokenizer/vocabulary compatibility checks in §5.5 pass.
6. The code follows the constraints in §5:
   - correct KV-cache reuse and cropping (§5.4): after every round the
     target cache holds exactly the committed sequence except its final token;
   - rejected draft tokens never remain in either cache;
   - all other agreed algorithm constraints remain in force (greedy only,
     single sequence, nothing out of scope).
7. Per-iteration statistics (§1.4) are recorded for every run.

If criterion 3 fails, apply the diagnostic procedure in §4.6 before drawing a
conclusion, save the diagnostic file (§4.7), and report the result with the
three separate statements in §4.8. Agreement with the no-cache reference does
**not** count as meeting criterion 3.

---

## 7. Decisions

### 7.1 Agreed

- **A1 — Numerical differences.** `results/baseline_greedy.json` is the
  primary reference. Any discrepancy is investigated with the diagnostic
  procedure in §4.6 (second greedy reference without KV-cache reuse), not
  treated immediately as a bug and not ignored.
- **A2 — Draft length.** `k = min(K, N − G)` with `K = 4`. The bonus token is
  skipped when the output-length limit has been reached.
- **A3 — EOS handling.** The target's `generation_config.eos_token_id` is the
  authoritative set of stopping IDs. The draft uses the same set to stop
  drafting. The baseline's stopping behavior is preserved.
- **A4 — Iteration statistics.** Recorded per iteration as in §1.4.
  Diagnostic only; no timing or performance optimization.
- **B1 — Statistics storage.** Per-iteration statistics are saved in the
  run's JSON results file, alongside the generated token IDs. A concise
  summary is printed in the terminal. No timing benchmarks (§1.4).
- **B2 — No-cache diagnostic reference.** When investigating a mismatch, first
  try ordinary greedy generation with the target model and `use_cache=False`.
  It is a diagnostic reference, not a replacement for the original baseline
  (§4.6).
- **B3 — Diagnostic results.** A separate diagnostic JSON file is created only
  when a mismatch occurs, with the relevant outputs and enough configuration
  to reproduce the comparison (§4.7).
- **B4 — Numerical mismatches.** Never accepted silently. Investigated with
  §4.6 and reported with three separate statements: exact baseline equality,
  agreement with the no-cache reference, and whether an algorithmic bug has
  been identified (§4.8).
- **B5 — Draft statistics.** Both `planned_k = min(K, N − G)` and the actual
  `drafted` are recorded (§1.4).

### 7.2 Still open

- **C1 — File names and locations.** The names and folder of the speculative
  run's results file and of the diagnostic file are not decided.
- **C2 — Contents of the terminal summary.** Which numbers the concise
  summary shows (for example totals of drafted / accepted / appended tokens,
  number of iterations) is not decided.
- **C3 — Top-2 logit margin.** §4.6 step 4 looks at the gap between the two
  best target tokens at the first differing position. Should this margin be
  saved in the diagnostic file (§4.7)?
- **C4 — Runs with `K = 1` and `K = 4`.** Do they share one results file and
  one diagnostic file, or does each `K` get its own?
- **C5 — Overall verdict after a numerical mismatch.** §4.8 says how to report
  it, and criterion 3 is not met. It is not decided whether V1 can still be
  considered finished in that case, or what the next step would be.
