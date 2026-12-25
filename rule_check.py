"""Check two rules for the reported cached-token count against every call of every run.

    python rule_check.py            # all runs under results/
    python rule_check.py vllm035    # only labels with this prefix

plain   the shared prefix with earlier requests, rounded down to a block
saved   the largest saved-state position inside the shared prefix, where a state is
        saved at the last block boundary of each prompt and at the block boundary where
        a request stopped matching the cache (what vLLM's scheduler does for models with
        linear-attention or Mamba layers, see `_mamba_block_aligned_split`)

The block size is taken from the data: the greatest common divisor of the cached counts.

Both rules need the exact shared prefix of each request, which `run.py` records only
when the server has vLLM's `/tokenize` route. Runs made with `--no-tokenize` (SGLang,
llama.cpp) are listed as skipped.
"""
from __future__ import annotations

import collections
import json
import math
import sys
from functools import reduce
from pathlib import Path

RESULTS = Path(__file__).parent / "results"


def check(label: str) -> dict | None:
    d = RESULTS / label
    rows = [json.loads(line) for line in (d / "trim.jsonl").read_text().splitlines()]
    if any(r.get("shared_prefix_tokens") is None for r in rows):
        return None
    meta = json.loads((d / "trim.meta.json").read_text())
    block = reduce(math.gcd, [r["cached_tokens"] for r in rows if r["cached_tokens"] > 0])
    sessions = collections.defaultdict(list)
    for r in rows:
        sessions[(r["policy"], r["session"])].append(r)
    plain_wrong, saved_wrong, zero_where_head = 0, 0, 0
    for rs in sessions.values():
        rs.sort(key=lambda r: r["call"])
        # Saved positions left by earlier requests of this session; the first one is the
        # head-only request that `run.py` sends before the sessions start.
        saved = [{meta["head_prompt_tokens"] // block * block}]
        shared_with_previous = []
        for r in rs:
            shared, prompt = r["shared_prefix_tokens"], r["prompt_tokens"]
            shared_with_previous.append(shared)
            best, common = 0, float("inf")
            for j in range(len(saved) - 1, -1, -1):
                # the prefix shared with an older request is the shortest link on the way to it
                common = min(common, shared_with_previous[j])
                usable = [p for p in saved[j] if p <= common and p < prompt]
                if usable:
                    best = max(best, max(usable))
            if best != r["cached_tokens"]:
                saved_wrong += 1
                zero_where_head += r["cached_tokens"] == 0
            plain_wrong += shared // block * block != r["cached_tokens"]
            saved.append({prompt // block * block, shared // block * block})
    return {"label": label, "version": meta.get("server_version"), "note": meta.get("note", ""),
            "block": block, "calls": len(rows), "plain_wrong": plain_wrong,
            "saved_wrong": saved_wrong, "zero_where_head": zero_where_head}


def main():
    prefix = sys.argv[1] if len(sys.argv) > 1 else ""
    labels = sorted(p.name for p in RESULTS.iterdir()
                    if p.name.startswith(prefix) and (p / "trim.jsonl").exists()
                    and not p.name.startswith(("_", "mock")))
    print(f"{'run':38s} {'block':>5s} {'calls':>5s} {'plain wrong':>11s} {'saved wrong':>11s}")
    for label in labels:
        c = check(label)
        if c is None:
            print(f"{label:38s} skipped: no shared-prefix column (run made with --no-tokenize)")
            continue
        print(f"{c['label']:38s} {c['block']:5d} {c['calls']:5d} {c['plain_wrong']:11d} {c['saved_wrong']:11d}")


if __name__ == "__main__":
    main()
