# Prefix-cache experiments

Scripts and raw results behind the write-up
[A sliding-window history breaks your agent's prefix cache](https://alekseiprikhodko.substack.com/p/a-sliding-window-history-breaks-your).
They measure, call by call, where a prefix-cache hit ends when an agent trims its
history, on an OpenAI-compatible server.

A prefix cache matches a request from its first token. An agent that keeps its
history under a cap by dropping the oldest entry each time a new one arrives
shifts every token after the static head on every call, so the hit stops at the
head. Dropping a batch of entries at once leaves the history unchanged between
two cuts, and the hit reaches into the history on every call except the one
right after a cut (more than one on a hybrid model, depending on prompt layout).

The numbers are in [RESULTS.md](RESULTS.md), a copy of the write-up is in
[ARTICLE.md](ARTICLE.md), and `python check_article.py` recomputes every number in
the write-up from the raw results.

## Experiments

| Experiment | Question | Output |
|---|---|---|
| `trim` | Where does the cache hit end under each history policy? | Cached tokens per call for no trimming, FIFO, and batch trimming |
| `tools` | What does a per-request value in a tool description cost? | Cached share with a static tool list and with a changing one |
| `threshold` | What is the smallest cacheable prefix, and in what steps does the hit grow? | Cached tokens against shared-prefix length |
| `ttft` | How much latency does a cached prefix save? | Time to first token with nothing cached and with the prefix cached, by prompt size |

## Run

Python 3.11 or later with the packages in `requirements.txt`.

```bash
python selfcheck.py
```

runs everything against the bundled mock server (no GPU, no key) and checks the
results. Against vLLM:

```bash
pip install vllm==0.35.0
vllm serve Qwen/Qwen3-1.7B --enable-prompt-tokens-details --enforce-eager --max-model-len 16384 --gpu-memory-utilization 0.8
python run.py all --base-url http://localhost:8000/v1 --label my-run --cache-salt --sessions 3
python analyze.py my-run
```

`run.py` writes `results/<label>/<experiment>.jsonl` and a `.meta.json` with the
parameters, the server version, and an optional `--note`. `analyze.py` prints a
Markdown summary and writes `results/<label>/figures/*.png`.

vLLM must be started with `--enable-prompt-tokens-details`, or it reports no
cached tokens. `--max-model-len` must be at least 16384 for the default sizes,
because the no-trimming control grows past 10,000 tokens. `--cache-salt` adds a
per-run salt to every request, a vLLM option that keeps one run from hitting
blocks left by another; leave it off for other servers. Qwen3.5-2B was served
with `--language-model-only` added.

All four experiments have run against vLLM and the mock. The `trim` experiment
has also run against SGLang 1.0.1 and llama.cpp 1.2.0 (section 8 of RESULTS.md).
For a server other than vLLM pass `--no-tokenize` (the exact shared-prefix column
needs vLLM's `/tokenize` route) and leave `--cache-salt` off:

```bash
python -m sglang.launch_server --model-path Qwen/Qwen3-1.7B --enable-cache-report --context-length 16384
python run.py trim --base-url http://localhost:30000/v1 --label my-sglang-run --sessions 3 --no-tokenize --tool-choice auto
```

```bash
llama-server -m Qwen3-1.7B-Q8_0.gguf -c 16384 -np 1 -ngl 99 --port 8091
python run.py trim --base-url http://localhost:8091/v1 --label my-llamacpp-run --sessions 3 --no-tokenize
```

SGLang reports cached tokens only with `--enable-cache-report`, and it leaves the
tool definitions out of the prompt when a request has `tool_choice: "none"`, the
default here, so pass `--tool-choice auto`. Add `--cache-reuse 256` to
`llama-server` to let it shift cached chunks to a new position. For a hosted API
add `--api-key-env NAME_OF_ENV_VAR`. Expect to adjust `client.py` for servers
that reject `max_tokens` or `temperature`.

## Commands behind each table

The vLLM rows all have `--base-url http://localhost:8000/v1 --cache-salt`.

| Results | Command |
|---|---|
| Three policies, both models (`vllm035-qwen3-1.7b`, `vllm035-qwen35-2b`) | `run.py all --sessions 3` |
| Batch 10, batch 40 (`-batch10`, `-batch40`) | `run.py trim --policies bulk --batch 10 --calls 80 --sessions 1` (or `--batch 40`) |
| Four entries per call (`-e4`) | `run.py trim --policies bulk --entries-per-call 4 --calls 80 --sessions 1` |
| Higher cap (`-cap50`) | `run.py trim --policies bulk --cap 50 --batch 20 --calls 85 --sessions 3` |
| Long entries (`-big`) | `run.py trim --policies fifo,bulk --entry-words 400 --cap 20 --batch 10 --calls 40 --sessions 3` |
| System prompt length, hybrid model (`-sys1500` to `-sys2000`) | `run.py trim --policies bulk --calls 80 --sessions 1 --system-words 1500` (and 1700, 1800, 1900, 2000) |
| Short state message, hybrid model (`-state100`) | `run.py trim --policies bulk --calls 80 --sessions 1 --state-words 100` |
| Retention option alone (`-ret`, `-ret-batch10`, `-sys1800-ret`, `-sys1900-ret`) | `run.py trim --sessions 1` for `-ret`, the commands above for the other three, against a server started with `--prefix-cache-retention-interval 576` |
| Chunked prefill alone (`-sys1800-chunk`) | the `-sys1800` command, server started with `--max-num-batched-tokens 576` |
| Chunked prefill with retention (`-chunk-ret`, `-sys1800-chunk-ret`) | `run.py trim --sessions 1` for `-chunk-ret` and the `-sys1800` command, server started with `--max-num-batched-tokens 576 --prefix-cache-retention-interval 576` |
| SGLang 1.0.1 (`sglang101-qwen3-1.7b`, `sglang101-qwen35-2b`) | `run.py trim --sessions 3 --no-tokenize --tool-choice auto`, without `--cache-salt`; server flags in section 8 of RESULTS.md |
| llama.cpp 1.2.0 (`llamacpp120-qwen3-1.7b`, `llamacpp120-qwen35-2b`) | `run.py trim --sessions 3 --no-tokenize`, without `--cache-salt` |
| llama.cpp 1.2.0 with KV shifting (`-reuse256`) | `run.py trim --policies fifo,bulk --sessions 3 --no-tokenize` against `llama-server --cache-reuse 256` |

The `vllm033-*` directories are the first set of runs, on vLLM 0.33.0. The eight
runs made on 7 December 2026 (`vllm033-qwen3-1.7b`, `vllm033-qwen35-2b`, and
their `-batch10`, `-batch40`, `-e4` variants) went through an SSH tunnel, which
delayed the first streamed token on some calls. Their token counts are good and
their timings are not.

## The workload

`workload.py` builds a synthetic agent session: tool schemas and a system prompt
(the static head), a history of alternating user and assistant entries, and one
state message that is rebuilt on every call and not kept. The history grows by
`--entries-per-call` between calls. The policies are `grow` (never trim, the
control), `fifo` (keep the last `--cap` entries), and `bulk` (when the history
exceeds `--cap`, drop the oldest `--batch` entries at once).

Under `bulk` a cut happens once every `batch / entries_per_call` calls, so the
share of calls at the cap whose hit reaches the history should be
`1 - entries_per_call / batch`. `analyze.py` prints the measured share next to
this prediction.

`history.py` has the same batch policy as a small class for use in an agent. The
experiments do not go through it; `selfcheck.py` checks that it gives the same
windows as the workload, and that a cut never leaves a tool result without its
call.

## What these runs do not show

- The assistant turns are scripted and the model's answers are not fed back, so
  the request bytes are the same on every run. There are no tool calls in the
  sessions and no decisions to get worse.
- There is one client and one call at a time. The cache is small on an 8 GB card
  and blocks are evicted constantly, but never blocks the next call needs. Under
  load, hits are lost to eviction as well.
- Sizes are set in words. Token counts come from the server and differ by
  tokenizer.
- Latency from a small model on one GPU in eager mode does not transfer to
  another model or machine.
- No hosted API was run.
- `mock_server.py` implements a plain block-hash cache so the scripts can be
  tested. Results under `results/mock-*` are not measurements.

## Files

| File | What it is |
|---|---|
| `workload.py` | Deterministic agent session and the three trimming policies |
| `history.py` | The batch-trimming history as a class |
| `client.py` | Streaming client: prompt tokens, cached tokens, time to first token, `/tokenize` |
| `run.py` | The four experiments |
| `analyze.py` | Summary tables and figures |
| `diagram.py` | The explanatory diagram in `figures/` |
| `mock_server.py` | OpenAI-compatible stand-in with a block-hash prefix cache |
| `selfcheck.py` | Runs everything against the mock and asserts the expected behaviour |
| `rule_check.py` | Checks two rules for the cached-token count against every call of every run |
| `check_article.py` | Recomputes every number and quoted log row of `ARTICLE.md` from the results |
| `notes/` | The engine traceback from the `--prefix-match-unit 16` crash |
