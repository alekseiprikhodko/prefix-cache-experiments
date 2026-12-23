"""Draws the diagram of what a prefix cache can reuse from the previous request.

    python diagram.py [out.png]

Widths are not to scale. The figure has no data in it; the measured picture is
`results/<label>/figures/trim.png`, written by `analyze.py`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from analyze import AXIS, BLUE, INK, INK2, MUTED, SURFACE  # also sets the shared rcParams

HERE = Path(__file__).parent
REUSED = "#a9c9ef"          # a tint of BLUE: the part served from the cache
X0, GAP, H, PITCH = 30.0, 0.5, 1.0, 2.5  # left edge of the bars, gap, bar height, row pitch

# (row label, [(segment text, width, reused?)], line under the bar, x of a marker or None)
ROWS = [
    ("History only grows\n(append-only)",
     [("System prompt and tools", 38, True), ("History", 34, True), ("new", 6, False),
      ("Current state", 14, False)],
     "Reused: everything except the newest entries", None),
    ("Oldest entries dropped\non every call (FIFO)",
     [("System prompt and tools", 38, True), ("History: every entry has moved", 40, False),
      ("Current state", 14, False)],
     "Reused: only the static head (system prompt and tools)", None),
    ("A value inside the\nstatic head changed",
     [("", 9, True), ("System prompt and tools", 29, False), ("History", 40, False),
      ("Current state", 14, False)],
     "Reused: only what comes before the changed value", 9),
]


def draw(out: Path):
    fig, ax = plt.subplots(figsize=(10, 5.0))
    ax.set_axis_off()
    ax.set_xlim(0, X0 + 94)
    ax.set_ylim(-0.9, 3 * PITCH + 1.5)
    plt.rcParams["hatch.linewidth"] = 0.6

    top = 3 * PITCH + 0.9
    ax.text(0, top + 0.3, "What the cache can reuse from the previous request", fontsize=12,
            fontweight="bold", color=INK, va="bottom")
    # legend
    ax.add_patch(Rectangle((X0, top - 0.55), 3, 0.4, facecolor=REUSED, edgecolor="none"))
    ax.text(X0 + 4, top - 0.35, "Reused from the cache", va="center", color=INK2, fontsize=10)
    ax.add_patch(Rectangle((X0 + 30, top - 0.55), 3, 0.4, facecolor=SURFACE, edgecolor=MUTED,
                           hatch="////", linewidth=0.6))
    ax.text(X0 + 34, top - 0.35, "Computed again", va="center", color=INK2, fontsize=10)

    for i, (label, segments, note, marker) in enumerate(ROWS):
        y = (2 - i) * PITCH + 0.7
        ax.text(X0 - 2, y + H / 2, label, ha="right", va="center", color=INK, fontsize=10.5,
                linespacing=1.25)
        x = X0
        for text, width, reused in segments:
            w = width - GAP
            if reused:
                ax.add_patch(Rectangle((x, y), w, H, facecolor=REUSED, edgecolor="none"))
            else:
                ax.add_patch(Rectangle((x, y), w, H, facecolor=SURFACE, edgecolor=MUTED,
                                       hatch="////", linewidth=0.6))
            if text:
                ax.text(x + w / 2, y + H / 2, text, ha="center", va="center", color=INK, fontsize=10,
                        bbox=None if reused else dict(facecolor=SURFACE, edgecolor="none", pad=1.5))
            x += width
        if marker is not None:
            xm = X0 + marker - GAP / 2
            ax.plot([xm, xm], [y - 0.12, y + H + 0.12], color=INK, lw=1.2)
            ax.text(xm + 0.8, y + H + 0.16, "the value that changed", ha="left", va="bottom",
                    color=INK2, fontsize=9)
        ax.text(X0, y - 0.22, note, ha="left", va="top", color=INK2, fontsize=9.5)

    ax.text(0, -0.85, "Widths are not to scale. Reuse starts at the first token and stops at the first "
            "token that differs from the previous request.", color=MUTED, fontsize=8.5, va="bottom")
    ax.plot([X0, X0 + 92], [top - 1.05, top - 1.05], color=AXIS, lw=0.8)
    ax.text(X0, top - 1.0, "first token", ha="left", va="bottom", color=MUTED, fontsize=8.5)
    ax.text(X0 + 92, top - 1.0, "last token", ha="right", va="bottom", color=MUTED, fontsize=8.5)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    draw(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "figures" / "prefix-reuse.png")
