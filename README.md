# speculative-decoding-lab

Portfolio project on speculative decoding.

## Milestone 1: greedy baseline

Ordinary greedy generation with the target model `Qwen/Qwen3-1.7B-Base`.
These outputs are the reference: our speculative decoding must later produce
exactly the same generated token IDs.

- Script: `src/baseline_greedy.py`
- Output: `results/baseline_greedy.json`
- Device: Apple MPS, float16
- Generation: `do_sample=False`, `use_cache=True`, `max_new_tokens=32`
- Prompts (fixed):
  1. `The capital of France is`
  2. `def fibonacci(n):`
  3. `Once upon a time, in a small village,`

The JSON stores the model ID, device, dtype, generation config, library
versions, and for each prompt: the prompt, input token IDs, generated token
IDs only, and the decoded continuation.

## Setup

Python 3.11. The virtual environment lives one folder up (`../.venv`).

```bash
source ../.venv/bin/activate
pip install torch "transformers>=4.51"
```

## Run

From this folder:

```bash
python src/baseline_greedy.py
```

The first run downloads the model (about 4 GB) to the Hugging Face cache.
Needs about 4 GB of free memory; close large apps on an 8 GB Mac.
