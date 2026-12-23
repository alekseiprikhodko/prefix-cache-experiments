"""Summaries and figures for one results/<label>/ directory.

    python analyze.py vllm033-qwen35-2b

Prints a Markdown summary and writes results/<label>/figures/*.png.
"""
from __future__ import annotations

import json
import math
import sys
from functools import reduce
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent

# Two categorical hues, checked for colour-vision-deficiency separation (dE 24.7).
# Blue is the cache-friendly arm everywhere, orange the cache-breaking one.
BLUE, ORANGE = "#2a78d6", "#eb6834"
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "lines.linewidth": 2.0, "legend.frameon": False, "legend.fontsize": 9, "legend.labelcolor": INK2,
    "text.color": INK, "font.size": 10, "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "savefig.dpi": 200, "savefig.bbox": "tight",
})


def load(d: Path, name: str):
    p = d / f"{name}.jsonl"
    if not p.exists() or not p.read_text().strip():
        return None, None
    df = pd.DataFrame(json.loads(line) for line in p.read_text().splitlines())
    return df, json.loads((d / f"{name}.meta.json").read_text())


def step_size(values) -> int:
    """Greatest common divisor of the non-zero cached-token counts: the block size,
    when the engine caches in fixed blocks; 1 or a small number when it does not."""
    vals = [int(v) for v in values if v > 0]
    return reduce(math.gcd, vals) if vals else 0


def thousands(ax, axis="y"):
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def trim(d: Path, out: Path):
    df, meta = load(d, "trim")
    if df is None:
        return
    shape, head = meta["shape"], meta["head_prompt_tokens"]
    e, cap, batch = shape["entries_per_call"], shape["cap"], shape["batch"]
    df["at_cap"] = df["call"] * e > cap
    df["reaches_history"] = df["cached_tokens"] > head
    predicted = {"grow": 1.0, "fifo": 0.0, "bulk": 1 - e / batch}
    print(f"### trim — {meta['model']}\n")
    print(f"History grows by {e} entries per call, cap {cap}, bulk batch {batch}; "
          f"{meta['sessions']} session(s) x {meta['calls']} calls. Static head: {head:,} prompt tokens, "
          f"{meta['head_cached_tokens']:,} cached when sent twice. "
          f"Cached-token step: {step_size(df['cached_tokens'])}.\n")
    print("| Policy | Prompt tokens per call | Served from cache | Calls whose hit reaches the history | "
          "Predicted | Tokens processed per call | Time to first token, median | mean | p95 |")
    print("|---|---|---|---|---|---|---|---|---|")
    print_rows = []
    for policy, g in df.groupby("policy", sort=False):
        c = g[g["at_cap"]]
        if c.empty:
            continue
        ttft = c["ttft_s"].dropna() * 1000
        print(f"| {policy} | {c['prompt_tokens'].mean():,.0f} | "
              f"{c['cached_tokens'].sum() / c['prompt_tokens'].sum():.1%} | "
              f"{int(c['reaches_history'].sum())} of {len(c)} | {predicted[policy]:.0%} | "
              f"{(c['prompt_tokens'] - c['cached_tokens']).mean():,.0f} | "
              f"{ttft.median():.0f} ms | {ttft.mean():.0f} ms | {ttft.quantile(0.95):.0f} ms |")
    print(f"\nAll columns are for calls after the history has reached the cap "
          f"(call {cap // e + 1} onwards).")
    if df["shared_prefix_tokens"].notna().any():
        lag = (df["shared_prefix_tokens"] - df["cached_tokens"])
        print(f"\nShared prefix with the previous call minus reported cached tokens: "
              f"median {lag.median():,.0f}, max {lag.max():,.0f} tokens.")
    print()

    df["processed_tokens"] = df["prompt_tokens"] - df["cached_tokens"]
    mean = df.groupby(["policy", "call"], sort=False)["cached_tokens"].mean().unstack(0)
    proc = df.groupby(["policy", "call"], sort=False)["processed_tokens"].mean().unstack(0)
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(9, 6.6), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 2], "hspace": 0.12})
    styles = {"grow": dict(color=MUTED, lw=1.4), "fifo": dict(color=ORANGE), "bulk": dict(color=BLUE)}
    names = {"grow": "No trimming (control)", "fifo": "Drop one entry per new entry (FIFO)",
             "bulk": f"Drop {batch} entries at once"}
    order = [p for p in ("grow", "fifo", "bulk") if p in mean]
    for policy in order:
        ax.plot(mean.index, mean[policy], label=names[policy], zorder=3, **styles[policy])
        ax2.plot(proc.index, proc[policy], zorder=3, **styles[policy])
    ax.axhline(head, color=AXIS, lw=1, zorder=1)
    ax.annotate("static head", (mean.index.max(), head), xytext=(0, 4), textcoords="offset points",
                ha="right", va="bottom", color=INK2, fontsize=9)
    for a in (ax, ax2):
        a.axvline(cap / e + 0.5, color=AXIS, lw=1, zorder=1)
        a.set_ylim(0, None)
        thousands(a)
    ax.annotate("history reaches the cap", (cap / e + 0.5, ax.get_ylim()[1]), xytext=(5, -2),
                textcoords="offset points", ha="left", va="top", color=INK2, fontsize=9)
    ax.set_ylabel("Prompt tokens served from cache")
    ax2.set_ylabel("Prompt tokens left to process")
    ax2.set_xlabel("LLM call in the session")
    ax.set_title("Where the cache hit ends, and what is left to process, by history-trimming policy")
    handles, labels = ax.get_legend_handles_labels()
    ax2.legend(handles, labels, loc="upper left", bbox_to_anchor=(0, -0.24), ncol=3)
    fig.savefig(out / "trim.png")
    plt.close(fig)


def tools(d: Path, out: Path):
    df, meta = load(d, "tools")
    if df is None:
        return
    df["fraction"] = df["cached_tokens"] / df["prompt_tokens"]
    print(f"### tools — {meta['model']}\n")
    print("| Tool list | Calls | Cached fraction, median | Cached tokens, min-max |")
    print("|---|---|---|---|")
    for phase, g in df.groupby("phase", sort=False):
        print(f"| {phase} | {len(g)} | {g['fraction'].median():.1%} | "
              f"{g['cached_tokens'].min():,}-{g['cached_tokens'].max():,} |")
    print()
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for phase, color, name in (("static", BLUE, "Tool list unchanged"),
                               ("dynamic", ORANGE, "One tool description changes per call")):
        g = df[df["phase"] == phase]
        ax.bar(g["step"], g["fraction"] * 100, width=0.6, color=color, label=name)
        if phase == "dynamic":      # near-zero bars are invisible; say the value
            for x, y in zip(g["step"], g["fraction"] * 100):
                ax.annotate(f"{y:.0f}%", (x, y), xytext=(0, 3), textcoords="offset points",
                            ha="center", va="bottom", color=INK2, fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_xticks(df["step"])
    ax.set_xlabel("Call (same messages every time)")
    ax.set_ylabel("Prompt served from cache, %")
    ax.set_title("A changing value in a tool description")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2), ncol=2)
    fig.savefig(out / "tools.png")
    plt.close(fig)


def threshold(d: Path, out: Path):
    df, meta = load(d, "threshold")
    if df is None:
        return
    hits = df[df["cached_tokens"] > 0]
    print(f"### threshold — {meta['model']}\n")
    if hits.empty:
        print("No hit at any prefix length tried.\n")
    else:
        miss = df[df["cached_tokens"] == 0]["prompt_tokens"]
        print(f"- Smallest prompt with a hit: {hits['prompt_tokens'].min():,} tokens "
              f"(largest without: {miss.max() if len(miss) else 0:,}).")
        print(f"- Cached-token step: {step_size(df['cached_tokens'])}; "
              f"distinct values: {', '.join(f'{int(v):,}' for v in sorted(hits['cached_tokens'].unique())[:8])}.")
        print(f"- Unexpected hits on the first call of a pair: "
              f"{int((df['first_call_cached_tokens'] > 0).sum())}.\n")
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    top = df["prompt_tokens"].max()
    ax.plot([0, top], [0, top], color=AXIS, lw=1)
    ax.annotate("everything cached", (top, top), xytext=(-6, 5), textcoords="offset points",
                ha="right", va="bottom", color=INK2, fontsize=9)
    # One dot per measured pair of requests; no line, so a single miss stays a single miss.
    ax.scatter(df["prompt_tokens"], df["cached_tokens"], s=42, color=BLUE,
               edgecolors=SURFACE, linewidths=1.5, zorder=3)
    ax.set_xlim(0, None)
    ax.set_ylim(0, None)
    ax.set_xlabel("Prompt tokens (the two requests differ only in the last message)")
    ax.set_ylabel("Tokens served from cache on the second request")
    ax.set_title("Cache hit versus shared-prefix length")
    thousands(ax)
    thousands(ax, "x")
    fig.savefig(out / "threshold.png")
    plt.close(fig)


def ttft(d: Path, out: Path):
    df, meta = load(d, "ttft")
    if df is None or df["ttft_s"].isna().all():
        return
    df["ttft_ms"] = df["ttft_s"] * 1e3
    med = df.groupby(["prefix_words", "arm"]).agg(prompt=("prompt_tokens", "median"),
                                                  cached=("cached_tokens", "median"),
                                                  ttft=("ttft_ms", "median")).unstack("arm")
    cold = df[df["arm"] == "cold"]
    slope, floor = np.polyfit(cold["prompt_tokens"], cold["ttft_ms"], 1)
    print(f"### ttft — {meta['model']}\n")
    print(f"Cold arm, least squares: TTFT = {floor:.0f} ms + {slope * 1000:.1f} ms per 1,000 prompt tokens "
          f"({meta['reps']} repetitions per size; a cold request has a unique first token).\n")
    print("| Prompt, tokens | Cached on warm call | TTFT cold, ms | TTFT warm, ms | Saved |")
    print("|---|---|---|---|---|")
    for _, r in med.iterrows():
        c, wm = r[("ttft", "cold")], r[("ttft", "warm")]
        print(f"| {r[('prompt', 'warm')]:,.0f} | {r[('cached', 'warm')]:,.0f} | {c:.0f} | {wm:.0f} | {1 - wm / c:.0%} |")
    print()
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for arm, color, name in (("cold", ORANGE, "Nothing cached"), ("warm", BLUE, "Prefix cached")):
        g = df[df["arm"] == arm]
        ax.scatter(g["prompt_tokens"], g["ttft_ms"], s=14, color=color, alpha=0.35, linewidths=0)
        m = g.groupby("prefix_words").agg(x=("prompt_tokens", "median"), y=("ttft_ms", "median"))
        ax.plot(m["x"], m["y"], color=color, marker="o", markersize=7, markeredgecolor=SURFACE,
                markeredgewidth=2, label=name + " (median)")
    ax.set_xlim(0, None)
    ax.set_ylim(0, None)
    ax.set_xlabel("Prompt tokens")
    ax.set_ylabel("Time to first token, ms")
    ax.set_title("Time to first token, cold versus cached prefix")
    thousands(ax, "x")
    ax.legend(loc="upper left")
    fig.savefig(out / "ttft.png")
    plt.close(fig)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    d = HERE / "results" / sys.argv[1]
    if not d.is_dir():
        sys.exit(f"no such results directory: {d}")
    out = d / "figures"
    out.mkdir(exist_ok=True)
    print(f"## {sys.argv[1]}\n")
    for f in (trim, tools, threshold, ttft):
        f(d, out)


if __name__ == "__main__":
    main()
