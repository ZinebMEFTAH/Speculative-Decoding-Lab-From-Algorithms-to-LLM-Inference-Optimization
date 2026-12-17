# Benchmark analysis

**Question:** is greedy speculative decoding faster than normal generation, and when?

**Short answer:** the outputs are always identical to normal generation, but in
these tests it was slower overall. With the 4B target, it was faster on the code
prompt: 10% less time with my K=4 version.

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

## Results

| Setup | Normal | Ours, K=1 | Ours, K=4 | Hugging Face, K=4 |
|---|---|---|---|---|
| Mac (8 GB), 1.7B target | 2.50 s | 3.75 s | 3.11 s | 2.72 s |
| Colab T4, 1.7B target | 1.35 s | 1.65 s | 1.74 s | 1.64 s |
| Colab T4, 4B target | 1.88 s | 2.11 s | 2.35 s | 2.14 s |

![Time of each mode compared with normal generation](../results/figures/time_vs_normal.png)

![Time per prompt with the 4B target](../results/figures/time_per_prompt_4b.png)

## What I learned

1. **The implementation holds up against the reference.** On the T4 with the 1.7B
   target, my K=4 times are within 2% of Hugging Face's on each prompt. With the 4B
   target, they are equal on France, mine is faster on code and slower on story.
2. **Predictable text helps.** With the 1.7B target, the draft got 26 of 26 tokens
   accepted on the code prompt, 25 of 30 on France and 24 of 35 on the story
   (K=4, measured on the Mac). Code is also the only prompt with a gain on the 4B target.
3. **The draft has to be much cheaper than the target.** From the T4 times, I
   estimate about 50 ms per draft step against 42 ms for the 1.7B target, and 45 ms
   against 58 ms for the 4B target. So each guess costs nearly as much as a real token.

The last point probably comes from the cost of launching many small GPU
operations, which depends more on the number of layers than on their size (28
layers in both the 0.6B and 1.7B models, 36 in the 4B). I have not measured this
directly.

## Limits

- Only 3 short prompts and 32 new tokens. Longer texts could behave differently.
- The Mac timings are noisy when both models are loaded (one run took 28.5 s).
  Memory is the likely cause, but I have not proven it.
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
