# Benchmark analysis

**Question:** is speculative decoding faster than normal generation, and when?

**Short answer:** it depends on how many draft tokens are accepted, and on the
hardware. With greedy decoding, the outputs are always identical to normal
generation. On a Colab T4 GPU, my K=4 version was slower overall, but faster on the
code prompt with the 4B target (10–20% less time over three runs). On my 8 GB Mac,
it took 9% less time than normal generation. With sampling, fewer draft tokens are
accepted, so it was slower on the T4 in most cases.

## What I compared

- **Normal generation:** the target model alone, with Hugging Face `generate`.
- **Ours, K=1 and K=4:** my implementation, in `src/speculative_greedy.py`.
- **Hugging Face, K=4:** their assisted generation, used only as a reference.

The draft model is always `Qwen3-0.6B-Base`. The target is `Qwen3-1.7B-Base` or
`Qwen3-4B-Base`.

Each mode runs 3 short prompts (France, code, story) with 32 new tokens, 6 times
each, after a warm-up. I report medians. Every output is checked against the
target's normal output, and all of them matched.

The runs are in random order. In my first version each mode ran one after the
other, and the last one (Hugging Face) looked much faster than mine. That gap
shrank a lot once the runs were shuffled.

Sampling is tested the same way, at temperatures 0.7 and 1.0, with 10 runs per
prompt. Sampled texts change every time and can have different lengths, so I report
time per token.

## Main results: Colab T4

The main results come from `notebooks/colab_benchmark.ipynb`, which anyone can
rerun. Each run is kept in its own folder in `results/colab/`. The numbers below
are from the latest run, `2026-12-18_t4`.

| Target | Normal | Ours, K=1 | Ours, K=4 | Hugging Face, K=4 |
|---|---|---|---|---|
| 1.7B | 1.38 s | 1.66 s | 1.76 s | 1.84 s |
| 4B | 1.76 s | 1.97 s | 1.99 s | 2.03 s |

![Time per prompt with the 4B target](../results/figures/time_per_prompt_4b.png)

Memory and token timing, from `benchmarks/latency_and_memory.py`:

| Target, mode | Peak memory | First token | Between tokens | Longest wait |
|---|---|---|---|---|
| 1.7B, normal | 3.5 GB | 45 ms | 42 ms | 56 ms |
| 1.7B, ours K=4 | 4.7 GB | 202 ms | 48 ms | 220 ms |
| 4B, normal | 8.1 GB | 62 ms | 58 ms | 73 ms |
| 4B, ours K=4 | 9.3 GB | 230 ms | 69 ms | 258 ms |

"Between tokens" is the average time per token after the first one. Speculative
decoding delivers tokens in bursts, one burst per round, so "longest wait" is the
longest pause between two bursts.

## Sampling: Colab T4

Median time per token, and the share of my draft tokens that were accepted:

| Target | Temperature | Normal | Ours, K=4 | Hugging Face, K=4 | Accepted (ours) |
|---|---|---|---|---|---|
| 1.7B | 0.7 | 42 ms | 62 ms | 63 ms | 66% |
| 1.7B | 1.0 | 42 ms | 69 ms | 73 ms | 54% |
| 4B | 0.7 | 55 ms | 69 ms | 69 ms | 65% |
| 4B | 1.0 | 55 ms | 75 ms | 72 ms | 59% |

![Time per token against the share of accepted draft tokens](../results/figures/time_vs_acceptance.png)

Each point is one prompt at one temperature. With the 4B target, speculative
decoding breaks even at about 80% acceptance, and was 9% faster at 94% (code,
temperature 0.7). With the 1.7B target, it was still slower at 90%, because the
target is too fast for the draft to save time.

## On a laptop: 8 GB Mac

| Target | Normal | Ours, K=1 | Ours, K=4 | Hugging Face, K=4 |
|---|---|---|---|---|
| 1.7B | 2.29 s | 2.56 s | 2.09 s | 2.14 s |

On the Mac, K=4 took 20% less time on code and 8% less on France, but 10% more on
the story. Peak memory was the same as on the T4.

The order in which the models are loaded mattered here. Loading the draft first
made every speculative mode much slower and less steady: K=4 took 3.3–3.4 s
instead of 2.1–2.2 s in my repeated checks, while normal generation did not change.
The benchmark now loads the target first. I don't know why yet; memory is the
likely reason. On Colab, the first run (`2026-12-17_t4_run1`) loaded the draft
first and gave similar results to the second, so the order does not seem to matter
there.

![Time of each mode compared with normal generation](../results/figures/time_vs_normal.png)

## What I learned

1. **The implementation holds up against the reference.** My K=4 times stay within
   12% of Hugging Face's on every prompt, and neither is consistently faster. The
   same holds with sampling.
2. **Acceptance decides.** Predictable text gets more draft tokens accepted. With
   greedy decoding and the 1.7B target, the draft got 26 of 26 tokens accepted on
   code, 25 of 30 on France and 24 of 35 on the story (K=4, measured on the Mac).
   Sampling adds randomness, so fewer are accepted, and fewer still at a higher
   temperature. Code has the best results everywhere.
3. **The draft has to be much cheaper than the target.** From the T4 times, I
   estimate roughly 40–60 ms per draft step, against 41–43 ms for the 1.7B target
   and 54–61 ms for the 4B target. So each guess costs nearly as much as a real
   token.
4. **There is a cost even when it is faster.** The draft adds about 1.2 GB of
   memory, the first token comes about 4 times later on the T4, and tokens arrive in bursts.

Point 3 probably comes from the cost of launching many small GPU operations,
which depends more on the number of layers than on their size (28 layers in both
the 0.6B and 1.7B models, 36 in the 4B). I have not measured this directly.

## Limits

- Only 3 short prompts and 32 new tokens. Longer texts could behave differently.
- The Mac timings still have rare spikes when both models are loaded (one K=4 run
  took 32 s). Memory is the likely cause, but I have not proven it.
- The greedy benchmark does not record acceptance, so I don't have it for the 4B
  target with greedy decoding.
- Timings change a little between Colab sessions. The gain on code with the 4B target
  was 10%, 11% and 20% in the three runs.
- The T4 is an older GPU. Newer GPUs could give different results.

## Reproduce

On a GPU: open `notebooks/colab_benchmark.ipynb` in Colab and run all cells.

On your own machine:

```bash
python src/baseline_greedy.py
python benchmarks/benchmark_v1.py
python benchmarks/latency_and_memory.py
python benchmarks/benchmark_sampling.py
python benchmarks/plot_results.py
```

Add `--target Qwen/Qwen3-4B-Base` to the first four commands for the 4B target.
