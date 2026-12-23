"""The batch-trimming history from the write-up, as a class you can drop into an agent.

The experiments do not go through this class: `workload.history_window` computes the
same window directly from the call number. `selfcheck.py` checks that the two agree,
and that a cut never leaves a tool result without its call.
"""
from __future__ import annotations


class History:
    """Keeps at most `cap` entries. On overflow it drops the oldest `batch` entries
    at once, so prompts built from it stay append-only between two cuts.

    Entries are message dicts in the Chat Completions format. A group of tool
    results must be no larger than `cap - batch`, or a cut could swallow the newest
    entries; the assert in `_cut` catches that case.
    """

    def __init__(self, cap: int, batch: int):
        assert 0 < batch < cap
        self.cap, self.batch = cap, batch
        self.entries: list[dict] = []   # oldest first

    def append(self, entry: dict) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.cap:
            del self.entries[:self._cut()]

    def _cut(self) -> int:
        cut = self.batch
        # a tool call goes together with its results
        while cut < len(self.entries) and self.entries[cut]["role"] == "tool":
            cut += 1
        assert cut < len(self.entries), "a group of tool results is larger than cap - batch"
        return cut
