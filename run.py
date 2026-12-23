"""Prefix-cache experiments against any OpenAI-compatible endpoint.

    python run.py trim      --base-url http://localhost:8000/v1 --label vllm
    python run.py tools     --base-url ... --label ...
    python run.py threshold --base-url ... --label ...
    python run.py ttft      --base-url ... --label ...
    python run.py all       --base-url ... --label ...

Each experiment appends rows to results/<label>/<experiment>.jsonl and writes the
run parameters to results/<label>/<experiment>.meta.json.

trim       Same agent session under three history policies. Shows where the cache
           hit ends on every call.
tools      One request repeated with a static tool list, then with a value in a
           tool description that changes per call.
threshold  Two requests sharing a prefix of growing length. Shows the minimum
           cacheable prefix and the step (block) size.
ttft       Time to first token with nothing cached versus a cached prefix, at
           several prompt sizes.
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
import time
from dataclasses import asdict
from pathlib import Path

import workload as w
from client import Endpoint, common_prefix

HERE = Path(__file__).parent


class Sink:
    def __init__(self, label: str, experiment: str, meta: dict):
        self.dir = HERE / "results" / label
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / f"{experiment}.jsonl"
        self.path.write_text("")
        (self.dir / f"{experiment}.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        self.n = 0

    def row(self, **kw):
        with self.path.open("a") as f:
            f.write(json.dumps(kw) + "\n")
        self.n += 1


def meta(args, ep: Endpoint, shape: w.Shape | None = None, **extra) -> dict:
    m = {"experiment": args.experiment, "label": args.label, "model": ep.model,
         "server_version": ep.server_version(), "nonce": args.nonce,
         "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **extra}
    if args.note:
        m["note"] = args.note
    if args.tool_choice != "none":
        m["tool_choice"] = args.tool_choice
    if shape is not None:
        m["shape"] = asdict(shape)
    return m


def shape_from(args) -> w.Shape:
    return w.Shape(system_words=args.system_words, n_tools=args.n_tools,
                   entry_words=args.entry_words, entries_per_call=args.entries_per_call,
                   state_words=args.state_words, cap=args.cap, batch=args.batch)


def run_trim(args, ep: Endpoint):
    shape = shape_from(args)
    head = w.head_only_request(shape)
    # Two calls: the first puts the static head in the cache, as other sessions of the
    # same agent would; the second reports how much of the head is cacheable.
    ep.call(head["messages"], head["tools"], salt=args.nonce)
    warm = ep.call(head["messages"], head["tools"], salt=args.nonce)
    head_tokens = ep.tokenize(head["messages"], head["tools"]) if args.tokenize else None
    sink = Sink(args.label, "trim", meta(args, ep, shape, calls=args.calls, sessions=args.sessions,
                                         head_prompt_tokens=warm.prompt_tokens,
                                         head_cached_tokens=warm.cached_tokens))
    for policy in args.policies:
        for s in range(args.sessions):
            session = f"{args.nonce}-{policy}-{s}"
            prev_tokens = None
            for call in range(args.calls):
                req = w.request(session, call, shape, policy)
                shared = None
                if head_tokens is not None:
                    toks = ep.tokenize(req["messages"], req["tools"])
                    if toks is not None:
                        shared = common_prefix(toks, head_tokens)
                        if prev_tokens is not None:
                            shared = max(shared, common_prefix(toks, prev_tokens))
                        prev_tokens = toks
                res = ep.call(req["messages"], req["tools"], salt=args.nonce)
                sink.row(policy=policy, session=s, call=call + 1,
                         history_entries=req["history_entries"], history_start=req["history_start"],
                         prompt_tokens=res.prompt_tokens, cached_tokens=res.cached_tokens,
                         shared_prefix_tokens=shared, ttft_s=res.ttft_s, total_s=res.total_s)
            print(f"  trim {policy:5} session {s}: {args.calls} calls", flush=True)
    return sink


def run_tools(args, ep: Endpoint):
    shape = shape_from(args)
    session = f"{args.nonce}-tools"
    sink = Sink(args.label, "tools", meta(args, ep, shape, cycles=args.cycles))
    warm = w.request(session, 12, shape, "grow")
    ep.call(warm["messages"], warm["tools"], salt=args.nonce)   # not recorded: fills the cache
    step = 0
    for cycle in range(args.cycles):
        for phase, n in (("static", 3), ("dynamic", 3)):
            for i in range(n):
                value = f"{args.nonce}-{cycle}-{i}" if phase == "dynamic" else None
                req = w.request(session, 12, shape, "grow", dynamic_tool_value=value)
                res = ep.call(req["messages"], req["tools"], salt=args.nonce)
                step += 1
                sink.row(step=step, cycle=cycle, phase=phase, prompt_tokens=res.prompt_tokens,
                         cached_tokens=res.cached_tokens, ttft_s=res.ttft_s, total_s=res.total_s)
    print(f"  tools: {step} calls", flush=True)
    return sink


def run_threshold(args, ep: Endpoint):
    sink = Sink(args.label, "threshold", meta(args, ep, min_words=args.min_words,
                                              max_words=args.max_words, step_words=args.step_words))
    for n in range(args.min_words, args.max_words + 1, args.step_words):
        system = f"[{args.nonce}-{n}] " + w.words(n, args.nonce, "threshold", n)
        first = ep.call([{"role": "system", "content": system},
                         {"role": "user", "content": "First question: summarize."}], salt=args.nonce)
        second = ep.call([{"role": "system", "content": system},
                          {"role": "user", "content": "Second question: list risks."}], salt=args.nonce)
        sink.row(prefix_words=n, prompt_tokens=second.prompt_tokens,
                 cached_tokens=second.cached_tokens, first_call_cached_tokens=first.cached_tokens)
    print(f"  threshold: {sink.n} prefix lengths", flush=True)
    return sink


def run_ttft(args, ep: Endpoint):
    sizes = [int(x) for x in args.sizes.split(",")]
    sink = Sink(args.label, "ttft", meta(args, ep, sizes_words=sizes, reps=args.reps))
    for n in sizes:
        for rep in range(args.reps):
            # A fresh nonce at the very start of the prompt: nothing can match, so the
            # cold arm is cold. Without it the cold arm hits the previous repetition.
            system = f"[{args.nonce}-{n}-{rep}] " + w.words(n, "ttft", n)
            for arm, question in (("cold", "First question: summarize."),
                                  ("warm", "Second question: list risks.")):
                res = ep.call([{"role": "system", "content": system},
                               {"role": "user", "content": question}], salt=args.nonce)
                sink.row(prefix_words=n, rep=rep, arm=arm, prompt_tokens=res.prompt_tokens,
                         cached_tokens=res.cached_tokens, ttft_s=res.ttft_s, total_s=res.total_s)
        print(f"  ttft {n} words: {args.reps} reps", flush=True)
    return sink


EXPERIMENTS = {"trim": run_trim, "tools": run_tools, "threshold": run_threshold, "ttft": run_ttft}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", choices=[*EXPERIMENTS, "all"])
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--label", required=True, help="results/<label>/, e.g. vllm033-qwen35-2b")
    ap.add_argument("--model", default=None, help="default: the first model the server lists")
    ap.add_argument("--api-key-env", default=None, help="name of the env var holding the API key")
    ap.add_argument("--cache-salt", action="store_true",
                    help="vLLM only: isolate this run in the cache with a per-run salt")
    ap.add_argument("--nonce", default=None, help="reuse to repeat a run byte for byte")
    ap.add_argument("--note", default=None,
                    help="free text stored in the run's meta.json, e.g. the server's flags")
    ap.add_argument("--tool-choice", default="none", choices=["none", "auto"],
                    help="sent with the tool list; use auto for SGLang, which drops the "
                         "tool definitions from the prompt for none")
    ap.add_argument("--no-tokenize", dest="tokenize", action="store_false",
                    help="skip /tokenize (vLLM route) and the exact shared-prefix column")
    g = ap.add_argument_group("workload (sizes in words)")
    g.add_argument("--system-words", type=int, default=1600)
    g.add_argument("--n-tools", type=int, default=10)
    g.add_argument("--entry-words", type=int, default=50)
    g.add_argument("--entries-per-call", type=int, default=2)
    g.add_argument("--state-words", type=int, default=350)
    g.add_argument("--cap", type=int, default=40)
    g.add_argument("--batch", type=int, default=20)
    g = ap.add_argument_group("trim")
    g.add_argument("--calls", type=int, default=60)
    g.add_argument("--sessions", type=int, default=2)
    g.add_argument("--policies", type=lambda s: s.split(","), default=list(w.POLICIES))
    g = ap.add_argument_group("tools")
    g.add_argument("--cycles", type=int, default=2)
    g = ap.add_argument_group("threshold")
    g.add_argument("--min-words", type=int, default=100)
    g.add_argument("--max-words", type=int, default=4000)
    g.add_argument("--step-words", type=int, default=100)
    g = ap.add_argument_group("ttft")
    g.add_argument("--sizes", default="500,1000,2000,3000,4500")
    g.add_argument("--reps", type=int, default=8)
    args = ap.parse_args(argv)
    args.nonce = args.nonce or secrets.token_hex(4)
    key = os.environ.get(args.api_key_env, "") if args.api_key_env else "EMPTY"
    if args.api_key_env and not key:
        sys.exit(f"environment variable {args.api_key_env} is empty")
    ep = Endpoint(args.base_url, args.model, key, cache_salt=args.cache_salt,
                  tool_choice=args.tool_choice)
    print(f"{args.label}: model {ep.model}, nonce {args.nonce}")
    names = list(EXPERIMENTS) if args.experiment == "all" else [args.experiment]
    for name in names:
        args.experiment = name
        sink = EXPERIMENTS[name](args, ep)
        print(f"{name}: {sink.n} rows -> {sink.path.relative_to(HERE)}")


if __name__ == "__main__":
    main()
