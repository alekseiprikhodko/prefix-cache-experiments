"""Run every experiment against the bundled mock and check the results make sense.

    python selfcheck.py

No GPU and no API key. It verifies the scripts, and that a plain block cache
behaves the way the write-up says. It does not measure any real engine.
"""
from __future__ import annotations

import json
import shutil
import socket
import threading
from pathlib import Path

import mock_server
import run
import workload as w
from history import History

HERE = Path(__file__).parent
LABEL = "_selfcheck"
BLOCK = 64


def rows(name: str) -> list[dict]:
    return [json.loads(line) for line in (HERE / "results" / LABEL / f"{name}.jsonl").read_text().splitlines()]


def check_history():
    """The class from the write-up gives the windows the experiments use, and never
    separates a tool call from its results."""
    for cap, batch, per_call in ((40, 10, 2), (40, 20, 2), (40, 20, 4), (50, 20, 2)):
        shape = w.Shape(cap=cap, batch=batch, entries_per_call=per_call)
        h, n = History(cap, batch), 0
        for call in range(200):
            for _ in range(per_call):
                h.append({"role": "user" if n % 2 == 0 else "assistant", "content": str(n)})
                n += 1
            start, end = w.history_window(n, shape, "bulk")
            assert [int(e["content"]) for e in h.entries] == list(range(start, end)), (cap, batch, call)
    # A tool loop: each step is one assistant message with 1 to `width` tool calls, then
    # their results. One of the settings has a group of 22 results, larger than the batch.
    for cap, batch, width in ((40, 20, 3), (12, 5, 6), (40, 10, 22), (9, 2, 6)):
        h = History(cap, batch)
        h.append({"role": "user", "content": "task"})
        for step in range(300):
            k = 1 + step % width
            h.append({"role": "assistant", "tool_calls": [f"{step}-{i}" for i in range(k)]})
            for i in range(k):
                h.append({"role": "tool", "tool_call_id": f"{step}-{i}"})
                assert 0 < len(h.entries) <= cap, (cap, batch, step, len(h.entries))
                calls = {c for e in h.entries for c in e.get("tool_calls", [])}
                assert all(e["tool_call_id"] in calls for e in h.entries if e["role"] == "tool"), \
                    "a tool result was left without its call"
    # A group of tool results that does not fit in cap - batch is refused, not silently dropped.
    h = History(8, 6)
    try:
        h.append({"role": "assistant", "tool_calls": list("abcdefgh")})
        for c in "abcdefgh":
            h.append({"role": "tool", "tool_call_id": c})
    except AssertionError:
        pass
    else:
        raise AssertionError("an oversized tool group should have been refused")
    print("history class: same windows as the workload; tool calls stay with their results")


def main():
    check_history()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = mock_server.serve(port, BLOCK, floor_s=0.002, per_token_s=2e-6)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = ["--base-url", f"http://127.0.0.1:{port}/v1", "--label", LABEL, "--cache-salt"]
    shape = w.Shape()
    try:
        run.main(["trim", *base, "--calls", "60", "--sessions", "1"])
        run.main(["tools", *base])
        run.main(["threshold", *base, "--min-words", "20", "--max-words", "400", "--step-words", "20"])
        run.main(["ttft", *base, "--sizes", "500,2000,4000", "--reps", "3"])

        trim = rows("trim")
        meta = json.loads((HERE / "results" / LABEL / "trim.meta.json").read_text())
        head = meta["head_prompt_tokens"]
        at_cap = [r for r in trim if r["call"] * shape.entries_per_call > shape.cap]
        reach = {p: sum(r["cached_tokens"] > head for r in at_cap if r["policy"] == p)
                    / sum(r["policy"] == p for r in at_cap) for p in w.POLICIES}
        print("share of at-cap calls whose hit reaches the history:", reach)
        assert reach["grow"] == 1.0
        assert reach["fifo"] == 0.0, "FIFO must stop at the static head on every call"
        expected = 1 - shape.entries_per_call / shape.batch
        assert abs(reach["bulk"] - expected) < 0.03, (reach["bulk"], expected)
        for r in trim:
            # A block cache returns the shared prefix rounded down to a full block.
            assert r["cached_tokens"] == r["shared_prefix_tokens"] // BLOCK * BLOCK, r

        tools = rows("tools")
        dyn = [r["cached_tokens"] for r in tools if r["phase"] == "dynamic"]
        stat = [r for r in tools if r["phase"] == "static"]
        # The changed value sits ~70 tokens into the prompt; only the block before it survives.
        assert max(dyn) <= 2 * BLOCK, "a changed tool description must lose the prefix after it"
        assert all(r["cached_tokens"] > 0.95 * r["prompt_tokens"] - BLOCK for r in stat)

        thr = rows("threshold")
        assert all(r["first_call_cached_tokens"] == 0 for r in thr)
        assert all(r["cached_tokens"] % BLOCK == 0 for r in thr)
        assert thr[0]["cached_tokens"] == 0 and thr[-1]["cached_tokens"] > 0

        ttft = rows("ttft")
        assert all(r["cached_tokens"] == 0 for r in ttft if r["arm"] == "cold")
        assert all(r["cached_tokens"] > 0 for r in ttft if r["arm"] == "warm")
        print("selfcheck passed")
    finally:
        server.shutdown()
        shutil.rmtree(HERE / "results" / LABEL, ignore_errors=True)


if __name__ == "__main__":
    main()
