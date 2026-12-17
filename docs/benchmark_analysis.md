# Benchmark analysis

**Question:** is greedy speculative decoding faster than normal generation, and when?

**Short answer:** the outputs are always identical to normal generation. The speed
depends on the setup. On my Mac, my K=4 version took 9% less time than normal
generation. On a Colab T4 GPU it was slower overall, except on the code prompt with
the 4B target (10% less time).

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

The target model is loaded before the draft model. On the 8 GB Mac, loading the
draft first made every speculative mode much slower and less steady: K=4 took
3.3–3.4 s instead of 2.1–2.2 s in my repeated checks, while normal generation did
not change. I don't know why yet; memory is the likely reason. The Colab runs were
made before this fix, with the draft loaded first.

## Results

| Setup | Normal | Ours, K=1 | Ours, K=4 | Hugging Face, K=4 |
|---|---|---|---|---|
| Mac (8 GB), 1.7B target | 2.29 s | 2.56 s | 2.09 s | 2.14 s |
| Colab T4, 1.7B target | 1.35 s | 1.65 s | 1.74 s | 1.64 s |
| Colab T4, 4B target | 1.88 s | 2.11 s | 2.35 s | 2.14 s |

![Time of each mode compared with normal generation](../results/figures/time_vs_normal.png)

![Time per prompt with the 4B target](../results/figures/time_per_prompt_4b.png)

## What I learned

1. **The implementation holds up against the reference.** On the Mac and on the T4
   with the 1.7B target, my K=4 times are within 3% of Hugging Face's on each prompt. With the 4B
   target, they are equal on France, mine is faster on code and slower on story.
2. **Predictable text helps.** With the 1.7B target, the draft got 26 of 26 tokens
   accepted on the code prompt, 25 of 30 on France and 24 of 35 on the story
   (K=4, measured on the Mac). On the Mac, K=4 saved 20% on code, 8% on France and
   lost 10% on the story. Code is also the only prompt with a gain on the 4B target.
3. **The draft has to be much cheaper than the target.** From the T4 times, I
   estimate about 50 ms per draft step against 42 ms for the 1.7B target, and 45 ms
   against 58 ms for the 4B target. So each guess costs nearly as much as a real token.

The last point probably comes from the cost of launching many small GPU
operations, which depends more on the number of layers than on their size (28
layers in both the 0.6B and 1.7B models, 36 in the 4B). I have not measured this
directly.

## Limits

- Only 3 short prompts and 32 new tokens. Longer texts could behave differently.
- The Mac timings still have rare spikes when both models are loaded (one K=4 run
  took 32 s). Memory is the likely cause, but I have not proven it.
- The Colab runs loaded the draft first. They were steady, so I don't think it
  changed them much, but I have not rerun them.
- The benchmark does not record acceptance, so I don't have it for the 4B target.
- Peak memory and time between tokens are not measured yet.

## Reproduce

```bash
python src/baseline_greedy.py
python benchmarks/benchmark_v1.py
python benchmarks/plot_results.py
```

Add `--target Qwen/Qwen3-4B-Base` to the first two commands for the 4B target. It
needs a GPU with enough memory, such as the Colab T4. The Colab results are saved in
`results/colab_t4/`.
