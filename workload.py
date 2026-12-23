"""Deterministic synthetic agent session.

One LLM call of the agent sends:

    [ tools + system prompt ]   static head, identical for every call and session
    [ history               ]   alternating user/assistant entries, grows by
                                `entries_per_call` between calls, trimmed by a policy
    [ state                 ]   one user message, new on every call

Nothing the model answers is fed back: assistant entries are scripted. That keeps
the byte stream identical across runs and policies, so any difference in cached
tokens comes from the trimming policy and nothing else.

Trimming policies:
    grow   never trim (control)
    fifo   keep the last `cap` entries; one entry leaves for each one that arrives
    bulk   when the history exceeds `cap`, drop the oldest `batch` entries at once
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass

POLICIES = ("grow", "fifo", "bulk")

_WORDS = (
    "account action active agent alert area backup balance batch branch buffer build "
    "cache call change channel check client cluster code column commit config connect "
    "context copy count create current customer daily data deploy detail device disk "
    "domain draft email endpoint error event export field file filter flag folder format "
    "gateway group handler header health history host image import index input instance "
    "invoice issue item job key label latency level limit line link list load local log "
    "manager memory message metric mode model module monitor network node note number "
    "object offset option order output owner packet page panel parameter partner path "
    "payment pending pipeline plan policy pool port process product profile project query "
    "queue range rate record region release replica report request reset resource result "
    "retry review role route rule runner sample schedule schema scope script search "
    "section segment server service session setting shard signal size snapshot source "
    "stage state status step storage stream summary support switch system table target "
    "task team template tenant test thread ticket timeout token topic total trace "
    "tracker traffic transfer trigger update upload usage user value version view volume "
    "warning watch window worker zone"
).split()


def words(n: int, *seed) -> str:
    """`n` pseudo-random common words; the same seed always gives the same text."""
    rng = random.Random(repr(seed))
    return " ".join(rng.choice(_WORDS) for _ in range(n))


@dataclass(frozen=True)
class Shape:
    """Sizes in words. One word is roughly 1.0-1.3 tokens; real counts come from the server."""

    system_words: int = 1600
    n_tools: int = 10
    tool_words: int = 60
    entry_words: int = 50
    entries_per_call: int = 2
    state_words: int = 350
    cap: int = 40
    batch: int = 20

    def __post_init__(self):
        for name in ("entries_per_call", "cap", "batch"):
            if getattr(self, name) % 2:
                # Entries alternate user/assistant. Dropping an odd number would leave
                # the window starting on an assistant turn, which chat templates reject.
                raise ValueError(f"{name} must be even")
        if not 0 < self.batch <= self.cap:
            raise ValueError("batch must be in 1..cap")


def tools(shape: Shape, dynamic_value: str | None = None) -> list[dict]:
    """Tool schemas in the OpenAI format. `dynamic_value` goes into the first
    tool's description, the way a timestamp or a per-request id does in real agents."""
    out = []
    for i in range(shape.n_tools):
        desc = words(shape.tool_words, "tool", i).capitalize() + "."
        if i == 0 and dynamic_value is not None:
            desc += f" Valid as of {dynamic_value}."
        out.append({
            "type": "function",
            "function": {
                "name": f"tool_{i:02d}",
                "description": desc,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "target": {"type": "string", "description": words(8, "arg", i, 0)},
                        "limit": {"type": "integer", "description": words(8, "arg", i, 1)},
                    },
                    "required": ["target"],
                },
            },
        })
    return out


def system_prompt(shape: Shape, head_nonce: str = "") -> str:
    lead = f"[deployment {head_nonce}] " if head_nonce else ""
    return (lead + "You are an operations agent. Decide the next action from the "
            "history and the current state.\n\n" + words(shape.system_words, "system"))


def history_window(n_entries: int, shape: Shape, policy: str) -> tuple[int, int]:
    """(index of the first kept entry, index after the last) once `n_entries` exist."""
    if policy == "grow":
        return 0, n_entries
    if policy == "fifo":
        return max(0, n_entries - shape.cap), n_entries
    if policy == "bulk":
        start = 0
        while n_entries - start > shape.cap:
            start += shape.batch
        return start, n_entries
    raise ValueError(policy)


def entry(session: str, idx: int, shape: Shape) -> dict:
    role = "user" if idx % 2 == 0 else "assistant"
    label = "Observation" if role == "user" else "Action"
    return {"role": role, "content": f"{label} {idx}: " + words(shape.entry_words, session, idx)}


def state_message(session: str, call: int, shape: Shape) -> dict:
    state = {
        "call": call,
        "session": session,
        "readings": words(shape.state_words, session, "state", call),
    }
    return {"role": "user", "content": "Current state:\n" + json.dumps(state) + "\nWhat next?"}


def request(session: str, call: int, shape: Shape, policy: str, *,
            head_nonce: str = "", dynamic_tool_value: str | None = None) -> dict:
    """Messages and tools for call number `call` (0-based) of one session."""
    n_entries = (call + 1) * shape.entries_per_call
    start, end = history_window(n_entries, shape, policy)
    messages = [{"role": "system", "content": system_prompt(shape, head_nonce)}]
    messages += [entry(session, i, shape) for i in range(start, end)]
    messages.append(state_message(session, call, shape))
    return {
        "messages": messages,
        "tools": tools(shape, dynamic_tool_value),
        "history_entries": end - start,
        "history_start": start,
    }


def head_only_request(shape: Shape, head_nonce: str = "") -> dict:
    """The static head plus a one-line user turn. Used to warm the head, the way other
    sessions of the same agent would, and to measure how many tokens it has."""
    return {
        "messages": [{"role": "system", "content": system_prompt(shape, head_nonce)},
                     {"role": "user", "content": "ping"}],
        "tools": tools(shape),
    }
