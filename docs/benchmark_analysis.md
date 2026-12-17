# Benchmark analysis

**Question:** is greedy speculative decoding faster than normal generation, and when?

**Short answer:** the outputs are always identical to normal generation, but the
speed depends on the hardware and the text. On a Colab T4 GPU, my K=4 version
was slower overall, though faster on the code prompt with the 4B target (11% less
time). On my 8 GB Mac, it took 9% less time than normal generation.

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

## Main results: Colab T4

The main results come from `notebooks/colab_benchmark.ipynb`, which anyone can
rerun. Each run is kept in its own folder in `results/colab/`. The numbers below
are from `2026-12-17_t4_run2`.

| Target | Normal | Ours, K=1 | Ours, K=4 | Hugging Face, K=4 |
|---|---|---|---|---|
| 1.7B | 1.33 s | 1.61 s | 1.78 s | 1.69 s |
| 4B | 1.73 s | 1.91 s | 1.97 s | 2.16 s |

![Time per prompt with the 4B target](../results/figures/time_per_prompt_4b.png)

Memory and token timing, from `benchmarks/latency_and_memory.py`:

| Target, mode | Peak memory | First token | Between tokens | Longest wait |
|---|---|---|---|---|
| 1.7B, normal | 3.5 GB | 44 ms | 41 ms | 54 ms |
| 1.7B, ours K=4 | 4.7 GB | 207 ms | 51 ms | 227 ms |
| 4B, normal | 8.1 GB | 59 ms | 55 ms | 72 ms |
| 4B, ours K=4 | 9.3 GB | 217 ms | 62 ms | 241 ms |

"Between tokens" is the average time per token after the first one. Speculative
decoding delivers tokens in bursts, one burst per round, so "longest wait" is the
longest pause between two bursts.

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
   10% of Hugging Face's on every prompt, and neither is consistently faster.
2. **Predictable text helps.** With the 1.7B target, the draft got 26 of 26 tokens
   accepted on the code prompt, 25 of 30 on France and 24 of 35 on the story
   (K=4, measured on the Mac). Code is the prompt with the best results everywhere.
3. **The draft has to be much cheaper than the target.** From the T4 times, I
   estimate about 50 ms per draft step against 41 ms for the 1.7B target, and about
   41 ms against 54 ms for the 4B target. So each guess costs nearly as much as a
   real token.
4. **There is a cost even when it is faster.** The draft adds about 1.2 GB of
   memory, the first token comes 4–5 times later on the T4, and tokens arrive in bursts.

Point 3 probably comes from the cost of launching many small GPU operations,
which depends more on the number of layers than on their size (28 layers in both
the 0.6B and 1.7B models, 36 in the 4B). I have not measured this directly.

## Limits

- Only 3 short prompts and 32 new tokens. Longer texts could behave differently.
- The Mac timings still have rare spikes when both models are loaded (one K=4 run
  took 32 s). Memory is the likely cause, but I have not proven it.
- The benchmark does not record acceptance, so I don't have it for the 4B target.
- The T4 is an older GPU. Newer GPUs could give different results.

## Reproduce

On a GPU: open `notebooks/colab_benchmark.ipynb` in Colab and run all cells.

On your own machine:

```bash
python src/baseline_greedy.py
python benchmarks/benchmark_v1.py
python benchmarks/latency_and_memory.py
python benchmarks/plot_results.py
```

Add `--target Qwen/Qwen3-4B-Base` to the first three commands for the 4B target.
