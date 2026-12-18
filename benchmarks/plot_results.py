"""Draw the benchmark plots from the saved results.

Usage (from the speculative-decoding-lab folder):
    python benchmarks/plot_results.py
"""

import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent.parent / "results"
FIGURES = RESULTS / "figures"

COLAB_RUN = RESULTS / "colab" / "2026-12-18_t4"  # the Colab run shown in the plots
SETUPS = {
    "Colab T4\n1.7B target": COLAB_RUN / "Qwen3-1.7B-Base" / "benchmark_v1.json",
    "Colab T4\n4B target": COLAB_RUN / "Qwen3-4B-Base" / "benchmark_v1.json",
    "Mac (8 GB)\n1.7B target": RESULTS / "benchmark_v1.json",
}
PROMPT_NAMES = ["France", "Code", "Story"]

# One color per mode, the same in both plots.
MODES = {
    "target_greedy": ("Normal generation", "#9c9c9c"),
    "speculative_k1": ("Ours, K=1", "#257de0"),
    "speculative_k4": ("Ours, K=4", "#f47230"),
    "hf_assisted_k4": ("Hugging Face, K=4", "#00b894"),
}
BAR_WIDTH = 0.24


def load_summary(path):
    return json.loads(path.read_text())["summary"]


def draw_bars(ax, modes, groups, values, label_format):
    """Grouped bars. values[mode] has one number per group."""
    for i, mode in enumerate(modes):
        name, color = MODES[mode]
        x = [g + (i - 1) * (BAR_WIDTH + 0.02) for g in range(len(groups))]
        bars = ax.bar(x, values[mode], BAR_WIDTH, label=name, color=color)
        ax.bar_label(bars, fmt=label_format, padding=3, fontsize=9, color="#191919")
    ax.set_xticks(range(len(groups)), groups)
    ax.tick_params(length=0, colors="#666666")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#d0d0d0")
    ax.grid(axis="y", color="#ececec", linewidth=1)
    ax.set_axisbelow(True)


def finish(fig, ax, title, ylabel, filename):
    ax.set_title(title, loc="left", fontsize=12, color="#191919", pad=34)
    ax.set_ylabel(ylabel, color="#666666")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=4, frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / filename, dpi=200)
    print(f"Saved {FIGURES / filename}")


def plot_setups():
    """Time of each mode compared with normal generation, for each setup."""
    modes = ["speculative_k1", "speculative_k4", "hf_assisted_k4"]
    summaries = [load_summary(path) for path in SETUPS.values()]
    ratios = {
        mode: [s[mode]["overall"]["median_latency_s"] / s["target_greedy"]["overall"]["median_latency_s"]
               for s in summaries]
        for mode in modes
    }
    fig, ax = plt.subplots(figsize=(8, 4.6))
    draw_bars(ax, modes, list(SETUPS), ratios, "%.2f")
    ax.axhline(1, color="#666666", linewidth=1.5, linestyle=(0, (6, 4)))
    ax.set_xlim(-0.5, 2.95)
    ax.text(2.93, 1.02, "normal = 1", ha="right", va="bottom", fontsize=9, color="#666666")
    finish(fig, ax, "With K=4, slower than normal generation on the T4, faster on the Mac",
           "Median time / normal (lower is better)", "time_vs_normal.png")


def plot_prompts():
    """Time per prompt with the 4B target."""
    modes = ["target_greedy", "speculative_k4", "hf_assisted_k4"]
    summary = load_summary(SETUPS["Colab T4\n4B target"])
    times = {
        mode: [summary[mode]["per_prompt"][str(i)]["median_latency_s"] for i in range(len(PROMPT_NAMES))]
        for mode in modes
    }
    fig, ax = plt.subplots(figsize=(8, 4.6))
    draw_bars(ax, modes, PROMPT_NAMES, times, "%.2f")
    finish(fig, ax, "With the 4B target on the T4, it was faster only on the code prompt",
           "Median time in seconds (lower is better)", "time_per_prompt_4b.png")


def plot_acceptance():
    """Sampling, ours K=4: one point per target, prompt and temperature."""
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for name, folder, color in (("1.7B target", "Qwen3-1.7B-Base", "#257de0"),
                                ("4B target", "Qwen3-4B-Base", "#f47230")):
        rows = json.loads((COLAB_RUN / folder / "benchmark_sampling.json").read_text())["measurements"]
        groups = {}
        for r in rows:
            groups.setdefault((r["prompt"], r["temperature"]), {}).setdefault(r["mode"], []).append(r)
        x, y = [], []
        for modes in groups.values():
            ours = modes["speculative_k4"]
            x.append(100 * sum(r["accepted"] for r in ours) / sum(r["drafted"] for r in ours))
            y.append(statistics.median(r["ms_per_token"] for r in ours)
                     / statistics.median(r["ms_per_token"] for r in modes["target_sampling"]))
        ax.scatter(x, y, s=70, color=color, edgecolor="white", linewidth=1.5, label=name, zorder=3)
    ax.axhline(1, color="#666666", linewidth=1.5, linestyle=(0, (6, 4)))
    ax.set_xlim(40, 100)
    ax.text(40.5, 1.02, "normal = 1", va="bottom", fontsize=9, color="#666666")
    ax.set_xlabel("Draft tokens accepted (%)", color="#666666")
    ax.tick_params(length=0, colors="#666666")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#d0d0d0")
    ax.grid(color="#ececec", linewidth=1)
    ax.set_axisbelow(True)
    finish(fig, ax, "The more guesses are accepted, the faster it gets (sampling, K=4, T4)",
           "Time per token / normal (lower is better)", "time_vs_acceptance.png")


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    plot_setups()
    plot_prompts()
    plot_acceptance()
