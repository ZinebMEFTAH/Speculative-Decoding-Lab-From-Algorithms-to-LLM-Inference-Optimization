# Speculative Decoding Lab

Speculative decoding written from scratch in PyTorch, tested against normal
generation and benchmarked against Hugging Face.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ZinebMEFTAH/Speculative-Decoding-Lab-From-Algorithms-to-LLM-Inference-Optimization/blob/main/notebooks/colab_benchmark.ipynb)

## The idea

A language model normally runs once for every token it writes. With speculative
decoding, a small **draft** model guesses the next few tokens, and the big
**target** model checks them all in one run:

1. The draft model proposes up to K tokens.
2. The target model checks them in a single forward pass.
3. Correct guesses are kept. The first wrong one is replaced by the target's own
   token, and the rest are dropped.

With greedy decoding, the output should be exactly what the target would have
written alone. With sampling, each guess is accepted with a probability chosen so
that the text follows exactly the target's own distribution. Only the speed changes.

## Results

Every greedy output matched normal generation, token for token, and statistical
tests check the sampling version. On a Colab T4 GPU, my K=4 version was slower
overall, but took 10–20% less time on the code prompt with the 4B target. On my 8 GB
Mac, it took 9% less time than normal generation.

![Time per token against the share of accepted draft tokens](results/figures/time_vs_acceptance.png)

The gain depends on how many guesses are accepted. With the 4B target and sampling,
it starts to pay off at about 80%. It also needs a draft model that is much cheaper
than the target. The full results, explanations and limits are in the
[benchmark analysis](docs/benchmark_analysis.md).

## What is in the repo

| Path | Content |
|---|---|
| `src/baseline_greedy.py` | Normal greedy generation, the reference for every test |
| `src/speculative_greedy.py` | My speculative decoding loop, with a KV cache for both models |
| `src/speculative_sampling.py` | The same loop with sampling |
| `src/check_tokenizer_compat.py` | Checks that the 0.6B and 1.7B models use the same tokens |
| `tests/` | Tests with small fake models, no download needed |
| `benchmarks/` | Greedy and sampling benchmarks, memory and token timing, plots |
| `notebooks/colab_benchmark.ipynb` | Runs everything on a Colab GPU |
| `docs/` | Specifications ([greedy](docs/classic_speculative_decoding_v1.md), [sampling](docs/speculative_sampling_v2.md)) and [benchmark analysis](docs/benchmark_analysis.md) |
| `results/` | Saved outputs, timings and figures |

The speculative decoding loop is my own implementation. The models, the KV cache
class and normal generation come from Hugging Face Transformers. Its assisted
generation is used only as a reference in the benchmark.

## Setup

You need Python 3.11 or later, and an Apple Silicon Mac or an NVIDIA GPU.

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch "transformers==5.20.2" matplotlib
```

## Run

```bash
python -m unittest discover tests         # tests
python src/baseline_greedy.py             # normal generation
python src/speculative_greedy.py --k 4    # speculative decoding, greedy
python src/speculative_sampling.py --k 4  # speculative decoding, sampling
python benchmarks/benchmark_v1.py         # greedy benchmark
python benchmarks/benchmark_sampling.py   # sampling benchmark
python benchmarks/latency_and_memory.py   # peak memory, time between tokens
python benchmarks/plot_results.py         # plots
```

The first run downloads the models. Both models together are heavy for an 8 GB Mac,
so close other apps. The baseline and the benchmark also accept a bigger target, for
example `--target Qwen/Qwen3-4B-Base`.

To run everything on a GPU without installing anything, use the Colab button at
the top. It works on the free T4 and on bigger paid GPUs.

## Next steps

- Study Medusa, then compare other ways of drafting
