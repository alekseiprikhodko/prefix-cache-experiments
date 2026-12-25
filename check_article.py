"""Recompute every number and every quoted log row of the write-up from the raw results.

    python check_article.py              # checks ARTICLE.md in this directory
    python check_article.py path/to.md   # or another copy of the text

Each check pairs a sentence, table row or log row of the text with a condition
recomputed from results/*/*.jsonl. A check fails when the condition is false or
when the quoted text is no longer in the article.
"""
from __future__ import annotations

import collections
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

import rule_check

HERE = Path(__file__).parent
RESULTS = HERE / "results"
ATTN, HYBRID = "vllm035-qwen3-1.7b", "vllm035-qwen35-2b"
HYBRID_033 = "vllm033-qwen35-2b"
WORDS = (1500, 1600, 1700, 1800, 1900, 2000)


def load(label: str, experiment: str = "trim") -> list[dict]:
    path = RESULTS / label / f"{experiment}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def meta(label: str) -> dict:
    return json.loads((RESULTS / label / "trim.meta.json").read_text())


def at_cap(label: str, policy: str) -> list[dict]:
    """Calls of one policy after the history has reached the cap."""
    shape = meta(label)["shape"]
    first = shape["cap"] // shape["entries_per_call"] + 1
    return [r for r in load(label) if r["policy"] == policy and r["call"] >= first]


def processed(r: dict) -> int:
    return r["prompt_tokens"] - r["cached_tokens"]


def ttft_ms(rows: list[dict]) -> list[float]:
    return [r["ttft_s"] * 1000 for r in rows]


def summary(label: str, policy: str) -> dict:
    rows, head = at_cap(label, policy), meta(label)["head_cached_tokens"]
    t = ttft_ms(rows)
    return {
        "n": len(rows),
        "prompt": st.mean(r["prompt_tokens"] for r in rows),
        "peak": max(r["prompt_tokens"] for r in rows),
        "share": 100 * sum(r["cached_tokens"] for r in rows) / sum(r["prompt_tokens"] for r in rows),
        "reach": sum(r["cached_tokens"] > head for r in rows),
        "proc": st.mean(processed(r) for r in rows),
        "median": st.median(t), "mean": st.mean(t), "p95": float(np.percentile(t, 95)),
        "min": min(t), "max": max(t),
        "entries": [r["history_entries"] for r in rows],
    }


def reach(label: str) -> tuple[int, int]:
    s = summary(label, "bulk")
    return s["reach"], s["n"]


def call(label: str, policy: str, number: int, session: int = 0) -> dict:
    return next(r for r in load(label)
                if r["policy"] == policy and r["session"] == session and r["call"] == number)


def sys_label(prefix: str, words: int) -> str:
    return f"{prefix}-qwen35-2b" + ("" if words == 1600 else f"-sys{words}")


class Checker:
    def __init__(self, article: str):
        self.article, self.ok, self.failed = article, 0, 0

    def claim(self, text: str, condition: bool, detail=""):
        if condition and text in self.article:
            self.ok += 1
            return
        self.failed += 1
        print("FALSE" if not condition else "NOT IN TEXT", "|", text, "|", detail)


def n0(x: float) -> str:
    return f"{x:,.0f}"


def check_headline_and_table(c: Checker):
    grow, fifo, bulk = (summary(ATTN, p) for p in ("grow", "fifo", "bulk"))
    cap50 = summary(ATTN + "-cap50", "bulk")
    c.claim("vLLM 0.35.0", meta(ATTN)["server_version"] == "0.35.0")
    c.claim("52% of the prompt, on all 120 calls I measured after the window filled",
            fifo["n"] == 120 and fifo["reach"] == 0 and round(fifo["share"]) == 52)
    c.claim("9 calls in 10 reused some history and 88% of the prompt came from cache",
            bulk["reach"] / bulk["n"] == 0.9 and cap50["reach"] / cap50["n"] == 0.9
            and round(bulk["share"]) == 88 and round(cap50["share"]) == 88)
    c.claim("that run had 75% fewer prompt tokens to process per call",
            round(100 * (1 - cap50["proc"] / fifo["proc"])) == 75)
    c.claim("its median time to first token was 86 ms instead of 284 ms", (round(fifo["median"]), round(cap50["median"])) == (284, 86))
    for name, s, growing in (("No trimming", grow, True), ("FIFO, cap 40", fifo, False),
                             ("Batches of 20, cap 40", bulk, False), ("Batches of 20, cap 50", cap50, False)):
        row = (f"| {name} | {n0(s['prompt'])}{' and growing' if growing else ''} | {s['share']:.1f}% | "
               f"{s['reach']} of {s['n']} | {n0(s['proc'])} | {s['median']:.0f} ms |")
        c.claim(row, True)
    spread = collections.defaultdict(list)
    for r in load(ATTN):
        spread[(r["policy"], r["call"])].append(r["prompt_tokens"])
    c.claim("within one token of each other on every call", max(max(v) - min(v) for v in spread.values()) <= 1)
    control = sorted((r for r in load(ATTN) if r["policy"] == "grow" and r["session"] == 0), key=lambda r: r["call"])
    growth = st.mean(b["prompt_tokens"] - a["prompt_tokens"] for a, b in zip(control, control[1:]))
    c.claim("grows by about 120 tokens on every call", 119 <= growth <= 122, growth)
    c.claim("it is slower than the batch rows although it processes fewer tokens",
            grow["median"] > max(bulk["median"], cap50["median"]) and grow["proc"] < min(bulk["proc"], cap50["proc"])
            and grow["prompt"] > max(bulk["prompt"], cap50["prompt"]))
    c.claim("(three sessions of 85 calls)", (meta(ATTN + "-cap50")["sessions"], meta(ATTN + "-cap50")["calls"]) == (3, 85))

    m = meta(ATTN)
    c.claim("about 3,200 tokens", 3150 <= m["head_prompt_tokens"] <= 3250, m["head_prompt_tokens"])
    c.claim("The window holds 40 entries (the cap) and is full at call 20",
            m["shape"]["cap"] == 40 and m["shape"]["entries_per_call"] == 2
            and call(ATTN, "fifo", 20)["history_entries"] == 40 and call(ATTN, "fifo", 19)["history_entries"] == 38)
    c.claim("Each got three sessions of 60 calls", (m["sessions"], m["calls"]) == (3, 60))

    big_fifo, big_bulk = summary(ATTN + "-big", "fifo"), summary(ATTN + "-big", "bulk")
    c.claim("entries of about 400 tokens and a cap of 20, the head was 27% of the prompt",
            round(big_fifo["share"]) == 27 and meta(ATTN + "-big")["shape"]["cap"] == 20)
    c.claim("FIFO processed 8,649 tokens per call where batches of 10 processed 2,067",
            (n0(big_fifo["proc"]), n0(big_bulk["proc"])) == ("8,649", "2,067")
            and meta(ATTN + "-big")["shape"]["batch"] == 10)


def check_log_rows(c: Checker):
    def line(r):
        return f"{r['call']:4d}{r['history_entries']:9d}{r['prompt_tokens']:8,d}{r['cached_tokens']:8,d}"
    for number in range(18, 24):
        c.claim(line(call(ATTN, "fifo", number)), True)
    for number in (20, 21, 22, 23, 30, 31, 32):
        c.claim(line(call(ATTN, "bulk", number)), True)
    shared = sorted({r["shared_prefix_tokens"] for r in at_cap(ATTN, "fifo")})
    c.claim("share only their first 3,188 or 3,189 tokens", shared == [3188, 3189], shared)
    c.claim("blocks of 64 tokens by default, so it reports 3,136, the head rounded down to a block boundary",
            meta(ATTN)["head_cached_tokens"] == 3136 and {r["cached_tokens"] for r in at_cap(ATTN, "fifo")} == {3136})


def check_hit_rate(c: Checker):
    exact = []
    for suffix, added, batch in (("-batch10", 2, 10), ("", 2, 20), ("-batch40", 2, 40), ("-e4", 4, 20)):
        a = reach(ATTN + suffix)
        exact.append(a[0] * batch == a[1] * (batch - added))      # a[0] / a[1] == 1 - added / batch
    caps = [meta(ATTN + s)["shape"]["cap"] for s in ("-batch10", "", "-batch40", "-e4")]
    c.claim("On Qwen3-1.7B the count matched in all four settings I tried, each with a cap of 40",
            exact == [True] * 4 and caps == [40] * 4, (exact, caps))


def check_hybrid(c: Checker):
    c.claim("576 tokens on vLLM 0.35 (544 on 0.33). For Qwen3-1.7B it is 64",
            (rule_check.check(HYBRID)["block"], rule_check.check(HYBRID_033)["block"], rule_check.check(ATTN)["block"])
            == (576, 544, 64))
    # default sizes: on 0.33 the boundary saved by call 21 lies past what call 22 shares, on 0.35 just inside
    old21, old22 = call(HYBRID_033, "bulk", 21), call(HYBRID_033, "bulk", 22)
    new21, new22 = call(HYBRID, "bulk", 21), call(HYBRID, "bulk", 22)
    def miss_calls(label):
        head = meta(label)["head_cached_tokens"]
        by_session = collections.defaultdict(list)
        for r in at_cap(label, "bulk"):
            if r["cached_tokens"] <= head:
                by_session[r["session"]].append(r["call"])
        return sorted(map(tuple, by_session.values()))
    c.claim("My first runs were on 0.33, where with my default sizes every cut cost two calls",
            reach(HYBRID_033) == (96, 120) and miss_calls(HYBRID_033) == [(21, 22, 31, 32, 41, 42, 51, 52)] * 3,
            miss_calls(HYBRID_033))
    c.claim("Then 0.35 lost one call per cut on the same workload",
            reach(HYBRID) == (108, 120) and miss_calls(HYBRID) == [(21, 31, 41, 51)] * 3
            and meta(HYBRID)["shape"] == meta(HYBRID_033)["shape"], miss_calls(HYBRID))
    c.claim("That is what happened with my default sizes on 0.33.",
            old21["prompt_tokens"] // 544 * 544 > old22["shared_prefix_tokens"])
    c.claim("On 0.35, the boundary fell 28 tokens before the end of the history.",
            new22["shared_prefix_tokens"] - new21["prompt_tokens"] // 576 * 576 == 28)

    cells = []
    for name, prefix in (("vLLM 0.33.0, block 544", "vllm033"), ("vLLM 0.35.0, block 576", "vllm035")):
        shares = [reach(sys_label(prefix, w)) for w in WORDS]
        cells += [round(100 * a / b) for a, b in shares]
        c.claim("| " + name + " | " + " | ".join(f"{a / b:.0%}" for a, b in shares) + " |", True)
    c.claim("in 8 of the 12 layouts", cells.count(80) == 8, cells)
    label = sys_label("vllm033", 2000)
    misses = [r["call"] for r in at_cap(label, "bulk") if r["cached_tokens"] <= meta(label)["head_cached_tokens"]]
    c.claim("The 87% cell went from one miss per cut to two after its fourth cut.",
            misses == [21, 31, 41, 51, 61, 62, 71, 72], misses)

    lag, per_call = [], []
    for w in WORDS:
        label = sys_label("vllm035", w)
        rows, head = at_cap(label, "bulk"), meta(label)["head_cached_tokens"]
        per_call.append(st.mean(processed(r) for r in rows))
        lag += [r["shared_prefix_tokens"] - r["cached_tokens"] for r in rows if r["cached_tokens"] > head]
    attention_lag = [r["shared_prefix_tokens"] - r["cached_tokens"] for r in at_cap(ATTN, "bulk")
                     if r["cached_tokens"] > meta(ATTN)["head_cached_tokens"]]
    c.claim("about 270 tokens short on average", 260 <= st.mean(lag) <= 280, st.mean(lag))
    fifo = summary(HYBRID, "fifo")
    one_miss, two_misses = [], []
    for w, proc in zip(WORDS, per_call):
        a, b = reach(sys_label("vllm035", w))
        (one_miss if a * 10 == b * 9 else two_misses).append(round(proc))
    c.claim("the two layouts with one miss per cut processed 914 and 1,014 tokens per call, "
            "and the four with two misses processed 1,009 to 1,054",
            one_miss == [914, 1014] and len(two_misses) == 4 and (min(two_misses), max(two_misses)) == (1009, 1054),
            (one_miss, two_misses))
    c.claim("FIFO processed 3,243 tokens per call in the default layout", round(fifo["proc"]) == 3243)

    # tokens recomputed because a hit resumes short of the shared prefix, against tokens recomputed by
    # the second miss after a cut, in every 0.35 layout that has a second miss
    costs = []
    for w in WORDS:
        label = sys_label("vllm035", w)
        rows, head = at_cap(label, "bulk"), meta(label)["head_cached_tokens"]
        hit_lag = sum(r["shared_prefix_tokens"] - r["cached_tokens"] for r in rows if r["cached_tokens"] > head)
        second = sum(r["shared_prefix_tokens"] - r["cached_tokens"] for r in rows
                     if r["cached_tokens"] <= head and r["history_entries"] == 24)
        if second:
            costs.append((w, hit_lag, second))
    c.claim("The larger cost is paid on every hit",
            len(costs) == 4 and all(lag_tokens > second for _, lag_tokens, second in costs), costs)

    def cached(label, calls):
        return [call(label, "bulk", n)["cached_tokens"] for n in calls]
    c.claim("the hybrid missed on five calls per cut on 0.33 and on two on 0.35",
            cached(HYBRID_033 + "-batch40", range(21, 27)) == [3264] * 5 + [3808]
            and cached(HYBRID + "-batch40", range(21, 24)) == [2880, 2880, 3456])
    c.claim("leaves two entries after a cut", call(HYBRID + "-batch40", "bulk", 21)["history_entries"] == 2)

    # the saved-state rule against every vLLM run of this model, except the two runs with both
    # server flags that change what is saved
    labels = sorted(p.name for p in RESULTS.iterdir()
                    if p.name.startswith("vllm") and "qwen35-2b" in p.name and not p.name.endswith("chunk-ret"))
    checks = [rule_check.check(label) for label in labels]
    calls, wrong = sum(x["calls"] for x in checks), sum(x["saved_wrong"] for x in checks)
    c.claim("reproduces the cached count vLLM reported for this model on 3,269 of 3,275 calls",
            (len(labels), calls, calls - wrong) == (26, 3275, 3269), (len(labels), calls, wrong))
    c.claim("vLLM reported nothing cached on the other six",
            sum(x["zero_where_head"] for x in checks) == wrong == 6)
    plain, flagged = "vllm035-qwen35-2b-sys1800", "vllm035-qwen35-2b-sys1800-chunk-ret"
    c.claim("`--max-num-batched-tokens 576` with `--prefix-cache-retention-interval 576`",
            all(f in meta(flagged)["note"] for f in ("--max-num-batched-tokens 576", "--prefix-cache-retention-interval 576"))
            and "--max-num-batched-tokens" not in meta(plain)["note"])
    c.claim("54 of 60 calls reused history instead of 48, and the median time to first token went from 90 ms to 97 ms",
            (reach(plain), reach(flagged)) == ((48, 60), (54, 60))
            and (round(summary(plain, "bulk")["median"]), round(summary(flagged, "bulk")["median"])) == (90, 97),
            (summary(plain, "bulk")["median"], summary(flagged, "bulk")["median"]))
    for label in ("vllm033", "vllm035"):
        ms = [meta(sys_label(label, w)) for w in WORDS]
        c.claim("One session of 80 calls (six cuts) per cell, three sessions of 60 for 1,600 words",
                [(m["sessions"], m["calls"]) for m in ms] == [(1, 80), (3, 60), (1, 80), (1, 80), (1, 80), (1, 80)])


def check_window_latency_cost(c: Checker):
    fifo, bulk, cap50 = summary(ATTN, "fifo"), summary(ATTN, "bulk"), summary(ATTN + "-cap50", "bulk")
    c.claim("swings between 22 and 40 entries and averages 31",
            (min(bulk["entries"]), max(bulk["entries"]), round(st.mean(bulk["entries"]))) == (22, 40, 31))
    c.claim("runs from 32 to 50 entries and averages 41. The prompt is then 1% longer than FIFO's on average and 11% longer at its peak",
            (min(cap50["entries"]), max(cap50["entries"]), round(st.mean(cap50["entries"]))) == (32, 50, 41)
            and round(100 * (cap50["prompt"] / fifo["prompt"] - 1)) == 1
            and round(100 * (cap50["peak"] / fifo["peak"] - 1)) == 11)
    c.claim("the 95th percentile of time to first token was 239 ms and FIFO's was 313 ms. The medians were 86 ms and 284 ms.",
            [round(x) for x in (cap50["p95"], fifo["p95"], cap50["median"], fifo["median"])] == [239, 313, 86, 284])

    def saving(read_price):
        cost = lambda s: s["proc"] + read_price * (s["prompt"] - s["proc"])
        return round(100 * (1 - cost(cap50) / cost(fifo)))
    c.claim("the cap-50 policy costs 60% less than FIFO", saving(0.1) == 60)
    c.claim("the model still has 75% fewer tokens to process",
            round(100 * (1 - cap50["proc"] / fifo["proc"])) == 75)


def check_caveats(c: Checker):
    def tools(label):
        rows = load(label, "tools")
        return [100 * st.median(r["cached_tokens"] / r["prompt_tokens"] for r in rows if r["phase"] == phase)
                for phase in ("static", "dynamic")]
    attention, hybrid = tools(ATTN), tools(HYBRID)
    c.claim("from 99.7% to 33.5% on Qwen3-1.7B", [f"{x:.1f}" for x in attention] == ["99.7", "33.5"], attention)
    c.claim("from 98.5% to zero on Qwen3.5-2B", f"{hybrid[0]:.1f}" == "98.5" and hybrid[1] == 0, hybrid)
    local = min(r["total_s"] - r["ttft_s"] for label in (ATTN, HYBRID, ATTN + "-cap50") for r in load(label))
    c.claim("on the same machine as the server", local > 0.1, local)
    tunnel = at_cap("vllm033-qwen3-1.7b", "fifo")
    every_local = min(r["total_s"] - r["ttft_s"] for d in RESULTS.iterdir() if d.name.startswith("vllm035")
                      for r in load(d.name))
    c.claim("though the 8-token reply takes over 100 ms to generate", every_local > 0.1, every_local)
    c.claim("on 28 of 120 FIFO calls the first token arrived within 20 ms of the last",
            len(tunnel) == 120 and sum(r["total_s"] - r["ttft_s"] < 0.020 for r in tunnel) == 28
            and "SSH tunnel" in meta("vllm033-qwen3-1.7b")["note"])


def check_other_engines(c: Checker):
    sglang, llamacpp = "sglang101", "llamacpp120"
    notes = [meta(f"{e}-qwen3-1.7b")["note"] for e in (sglang, llamacpp)]
    fifo = [summary(f"{e}-qwen3-1.7b", "fifo") for e in (sglang, llamacpp)]
    c.claim("I reran the main experiment on SGLang 1.0.1 (same GPU) and on the server from llama.cpp 1.2.0",
            notes[0].startswith("SGLang 1.0.1") and notes[1].startswith("llama.cpp 1.2.0")
            and notes[1].endswith("default cache flags"), notes)
    c.claim("neither had a hit past the head on any of the 120 calls after the window had filled",
            [(f["reach"], f["n"]) for f in fifo] == [(0, 120), (0, 120)])
    bulk = [summary(f"{e}-qwen3-1.7b", "bulk") for e in (sglang, llamacpp)]
    c.claim("with batches of 20 both reused history on 108 of 120",
            [(b["reach"], b["n"]) for b in bulk] == [(108, 120), (108, 120)])
    shifted = summary(llamacpp + "-qwen3-1.7b-reuse256", "fifo")
    c.claim("it reused the history on all 120 FIFO calls. It had 513 prompt tokens left to process per call, "
            "down from 2,810 without the flag",
            (shifted["reach"], shifted["n"], round(shifted["proc"]), round(fifo[1]["proc"])) == (120, 120, 513, 2810),
            (shifted["proc"], fifo[1]["proc"]))

    ours = summary(ATTN, "fifo")
    rounding = st.mean(r["shared_prefix_tokens"] - r["cached_tokens"] for r in at_cap(ATTN, "fifo"))
    c.claim("vLLM's 2,861 is the same prompt with the head rounded down to a block",
            round(ours["proc"]) == 2861 and abs(ours["prompt"] - fifo[1]["prompt"]) <= 2
            and abs((ours["proc"] - fifo[1]["proc"]) - rounding) <= 2, (ours["proc"], fifo[1]["proc"], rounding))

    def outcome(label, policy):
        rows = at_cap(label, policy)
        return summary(label, policy)["reach"], sum(r["cached_tokens"] == 0 for r in rows)
    c.claim("The flag changed nothing on the hybrid Qwen3.5-2B",
            all(outcome(llamacpp + "-qwen35-2b", p) == outcome(llamacpp + "-qwen35-2b-reuse256", p)
                for p in ("fifo", "bulk")))

    def after_cuts(label):
        rows = at_cap(label, "bulk")
        first = [r for r in rows if r["history_entries"] == 22]     # the call right after a cut
        misses = len(rows) - summary(label, "bulk")["reach"]
        return misses / len(first), [r["cached_tokens"] for r in first]
    on_llamacpp, on_sglang = after_cuts(llamacpp + "-qwen35-2b"), after_cuts(sglang + "-qwen35-2b")
    c.claim("A cut cost one call on llama.cpp and two on SGLang, and on SGLang the first "
            "of the two had nothing cached, not even the head",
            (on_llamacpp[0], on_sglang[0]) == (1, 2) and set(on_sglang[1]) == {0}, (on_llamacpp, on_sglang))


def check_class(c: Checker):
    from history import History

    def survives(group: int) -> bool:
        h = History(40, 20)
        try:
            for i in range(19):
                h.append({"role": "user" if i % 2 == 0 else "assistant", "content": "x"})
            h.append({"role": "assistant", "content": None, "tool_calls": []})
            for _ in range(group):
                h.append({"role": "tool", "content": "x"})
            for _ in range(41):
                h.append({"role": "user", "content": "x"})
        except AssertionError:
            return False
        return True
    c.claim("A group of results therefore can't be larger than `cap - batch`, which the second assert checks.",
            survives(20) and not survives(21))

    def rejected(cap, batch):
        try:
            History(cap, batch)
        except AssertionError:
            return True
        return False
    c.claim("A batch of 40 equals the cap, which the class above rejects", rejected(40, 40) and not rejected(40, 20))


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "ARTICLE.md"
    c = Checker(path.read_text())
    for section in (check_headline_and_table, check_log_rows, check_hit_rate, check_hybrid,
                    check_window_latency_cost, check_caveats, check_other_engines, check_class):
        section(c)
    print(f"checked {c.ok + c.failed} claims in {path.name}: {c.ok} hold, {c.failed} fail")
    sys.exit(1 if c.failed else 0)


if __name__ == "__main__":
    main()
