# Results: vLLM 0.35.0 and 0.33.0, two models, one GPU

Every number below comes from the `.jsonl` files under `results/`. `python
analyze.py <label>` reprints the per-run tables, and the README lists the
command behind each run.

Sections 1 to 7 are vLLM on one GPU. Section 8 repeats the main experiment on
SGLang 1.0.1 and llama.cpp 1.2.0.

## Setup

| | |
|---|---|
| Engine | vLLM 0.35.0 (runs of 17 December 2026) and vLLM 0.33.0 (runs of 7 and 17 December 2026) |
| Server flags | `--enable-prompt-tokens-details --enforce-eager --max-model-len 16384 --gpu-memory-utilization 0.8`, plus `--language-model-only` for Qwen3.5-2B |
| GPU | RTX 4060 Ti, 8 GB |
| Attention model | `Qwen/Qwen3-1.7B`. Block size 64 on 0.35 (16 on 0.33). KV cache 17,920 tokens on 0.35 |
| Hybrid model | `Qwen/Qwen3.5-2B`: 6 attention layers and 18 linear-attention (Gated DeltaNet) layers. Block size 576 on 0.35 (544 on 0.33). KV cache 58,637 tokens on 0.35 |
| Client | One client, one request at a time, `max_tokens=8`, `temperature=0`. On the same machine as the server for all runs of 17 December; on a laptop through an SSH tunnel for the runs of 7 December |
| Workload | Static head of about 3,200 tokens (10 tools plus system prompt), history entries of about 60 tokens, 2 entries added per call, cap 40 entries, a new state message of about 400 tokens on every call |

Time to first token is measured at the client, from sending the request to the
first streamed token. In the runs of 17 December the gap between the first token
and the end of the 8-token reply never drops below 104 ms. In the runs of
7 December it drops below 20 ms on 28 of 120 FIFO calls of the main run: the
tunnel sometimes delivered the first token together with the last. Timings from
7 December are therefore not quoted anywhere below.

## 1. FIFO trimming stops the hit at the static head, on every call

vLLM 0.35.0, 3 sessions of 60 calls per policy; the figures are for calls 21 to
60, after the history has reached 40 entries. The last row of each model is a
separate run of the batch policy with a cap of 50 (calls 26 to 85).

| Model | Policy | Prompt tokens per call | Served from cache | Calls whose hit reaches the history | Tokens processed per call | Median time to first token |
|---|---|---|---|---|---|---|
| Qwen3-1.7B (block 64) | no trimming | 8,467 | 93.6% | 120 of 120 | 542 | 98 ms |
| | FIFO, cap 40 | 5,997 | 52.3% | 0 of 120 | 2,861 | 284 ms |
| | batches of 20, cap 40 | 5,453 | 87.8% | 108 of 120 | 663 | 81 ms |
| | batches of 20, cap 50 | 6,071 | 88.1% | 162 of 180 | 725 | 86 ms |
| Qwen3.5-2B (block 576) | no trimming | 8,593 | 90.7% | 120 of 120 | 803 | 98 ms |
| | FIFO, cap 40 | 6,123 | 47.0% | 0 of 120 | 3,243 | 262 ms |
| | batches of 20, cap 40 | 5,579 | 83.6% | 108 of 120 | 914 | 87 ms |
| | batches of 20, cap 50 | 6,200 | 83.9% | 162 of 180 | 997 | 90 ms |

Under FIFO the cached count is the same number on all 120 at-cap calls of a
model: 3,136 tokens on Qwen3-1.7B and 2,880 on Qwen3.5-2B, the static head
rounded down to a block. Not one FIFO call at the cap reused a history token.

With a cap of 50 and a batch of 20 the window runs from 32 to 50 entries and
averages 41, against FIFO's fixed 40, so the prompt is about 1% longer than
FIFO's. On Qwen3-1.7B that policy processes 75% fewer tokens per call than FIFO,
its 95th-percentile time to first token is 239 ms against 313 ms, and its
slowest call (250 ms) is faster than FIFO's fastest (283 ms).

Over the 360 at-cap calls of the Qwen3-1.7B main run, time to first token fits
`-6 ms + 95.4 ms per 1,000 tokens processed + 6.8 ms per 1,000 cached tokens`
(R² 0.995).

![Cached and processed tokens per call, Qwen3-1.7B](results/vllm035-qwen3-1.7b/figures/trim.png)

![Cached and processed tokens per call, Qwen3.5-2B](results/vllm035-qwen35-2b/figures/trim.png)

## 2. The hit rate under batch trimming is `1 - e / batch` on the attention model

`e` is the number of history entries added per call, `batch` the number dropped
at once. A cut happens every `batch / e` calls, and the call that follows a cut
cannot reach the history. vLLM 0.35.0; one session of 80 calls per row, three
sessions of 60 for the 2 / 20 row.

| `e` | `batch` | Predicted | Qwen3-1.7B | Qwen3.5-2B |
|---|---|---|---|---|
| 2 | 10 | 80% | 48 of 60 | 48 of 60 |
| 2 | 20 | 90% | 108 of 120 | 108 of 120 |
| 2 | 40 | 95% | 57 of 60 | 54 of 60 |
| 4 | 20 | 80% | 56 of 70 | 56 of 70 |

On Qwen3-1.7B the reported cached count is the shared prefix with the previous
call rounded down to a block on every call of every run, on both versions
(1,275 calls on 0.35 with block 64, 780 on 0.33 with block 16).

The same four settings on 0.33.0 (runs of 7 December) gave 80%, 90%, 95%, 80%
on Qwen3-1.7B and 60%, 80%, 75%, 60% on Qwen3.5-2B. Section 3 explains the
difference between the two versions on the hybrid model.

## 3. A hybrid model resumes only from saved states

For attention layers a hit can end at any block boundary. For linear-attention
layers vLLM can resume only from a position where it saved the layer state. The
scheduler (`Scheduler._mamba_block_aligned_split` in
`vllm/v1/core/sched/scheduler.py`, at tags v0.33.0 and v0.35.0) stops the
prefill to save the state at the last block boundary of the prompt and at the
block boundary where the request stops matching the cache.

`python rule_check.py` checks two rules against every call. On the 26 runs of
this model that use the default saving behavior (3,275 calls: 1,260 on 0.33,
2,015 on 0.35), "resume from the largest saved position inside the shared
prefix" gives the reported cached count on all but 6 calls, and "shared prefix
rounded down to a block" is wrong on 109. The six exceptions are all on 0.35:
each is a call that shares only the head with earlier requests (the first call
of a session, or the call after a cut), and each reported 0 cached tokens. That
looks like the head's saved state having been evicted; it is not confirmed.

After a cut, the first call saves a state at the head and at the last block
boundary of its own prompt. If that boundary lies inside the state message,
which the next call does not share, the next call still resumes from the head,
and the cut costs two calls instead of one. Whether it does depends on where the
boundary falls. Batch of 20, two entries per call (predicted 90%), one session
of 80 calls per cell, three sessions of 60 for the 1,600-word cells:

| System prompt length (words) | 1,500 | 1,600 | 1,700 | 1,800 | 1,900 | 2,000 |
|---|---|---|---|---|---|---|
| vLLM 0.33.0, block 544 | 80% | 80% | 80% | 80% | 90% | 87% |
| vLLM 0.35.0, block 576 | 80% | 90% | 90% | 80% | 80% | 80% |

Eight of the twelve layouts lose two calls per cut. The 87% cell loses one call
at each of its first four cuts and two at the last two. With the state message
cut from about 400 tokens to about 150 (`--state-words 100`), 0.33 went from 80%
to 90%; on 0.35 that layout was already at 90%.

The share understates how much the layouts have in common. Even on a hit the
model resumes up to a block short of the shared prefix: on 0.35 the batch policy
recomputes about 270 shared tokens per hit call on average (28 on Qwen3-1.7B),
and processes 914 to 1,054 tokens per call across the six layouts, against
FIFO's 3,243.

Two misses is not a ceiling. With a batch equal to the cap, two entries remain
after a cut, and a call misses until an earlier request has saved a state inside
the retained history: five calls per cut on 0.33 (45 of 60), two on 0.35 (54 of
60).

Server options tried on 0.35.0, on the 1,800-word layout (48 of 60 by default):

| Flags | Calls that reuse history | Note |
|---|---|---|
| `--prefix-cache-retention-interval 576` | 48 of 60 | cached count identical to the default on every call, also in three other runs |
| `--max-num-batched-tokens 576` | 48 of 60 | prefill in chunks of one block |
| both | 54 of 60 | every hit lands on the shared prefix rounded down to a block; FIFO median time to first token 307 ms instead of 262 ms |
| `--prefix-match-unit 16`, alone or with `--enable-mamba-shared-prefix-checkpoint` | no result | the engine dies on the first requests, see `notes/prefix-match-unit-crash.txt` |

## 4. Longer history entries

vLLM 0.35.0, Qwen3-1.7B, entries of about 410 tokens, cap 20, batch 10, three
sessions of 40 calls; figures for calls 11 to 40.

| Policy | Prompt tokens per call | Served from cache | Calls whose hit reaches the history | Tokens processed per call | Median time to first token |
|---|---|---|---|---|---|
| FIFO | 11,785 | 26.6% | 0 of 90 | 8,649 | 951 ms |
| batches of 10 | 10,144 | 79.6% | 72 of 90 | 2,067 | 180 ms |

Under FIFO the cached share is the head's share of the prompt, so it falls as
the history gets heavier.

## 5. A changing value in one tool description

The same request sent repeatedly: three times with a fixed tool list, three
times with a value in the first tool's description that changes on each call,
twice over. vLLM 0.35.0.

| Model | Tool list | Cached tokens | Of prompt |
|---|---|---|---|
| Qwen3-1.7B | unchanged | 5,120 | 99.7% |
| | one value changes | 1,728 | 33.5% |
| Qwen3.5-2B | unchanged | 5,184 | 98.5% |
| | one value changes | 0 | 0% |

The two models differ because their chat templates place the tools differently.
Qwen3's template writes the system text first and the tool list after it, so the
system text survives. Qwen3.5's template writes the tool list first, so a change
in the first tool leaves nothing to reuse.

## 6. Minimum prefix and step

Pairs of requests that share a system prompt of growing length. vLLM 0.35.0.

| Model | Smallest prompt with a hit | Step of the cached count |
|---|---|---|
| Qwen3-1.7B | 132 tokens (the shortest tried), 64 cached | 64 |
| Qwen3.5-2B | 636 tokens, 576 cached | 576 |

On the hybrid model some longer pairs also reported no hit, for the reason in
section 3: the first request's saved state fell inside the part that differs.

## 7. Time to first token against prompt size

Eight repetitions per size, vLLM 0.35.0. The cold request starts with a token
sequence the server has never seen.

| Model | Cold fit | Warm, median | Saved at about 4,500 tokens |
|---|---|---|---|
| Qwen3-1.7B | 1 ms + 83 ms per 1,000 tokens | 41 to 47 ms | 88% |
| Qwen3.5-2B | 9 ms + 75 ms per 1,000 tokens | 52 to 57 ms | 84% |

## 8. The same sessions on SGLang and llama.cpp

Runs of 23 December 2026: the `trim` experiment with the default sizes, 3 sessions
of 60 calls per policy, figures for calls 21 to 60. SGLang 1.0.1 ran on the same
GPU as vLLM. llama.cpp 1.2.0 (`llama-server`) ran on an Apple M1 Max from 8-bit
GGUF files (Q8_0). Token counts do not depend on the machine or the weights'
precision, timings do, and the laptop was busy with other work, so llama.cpp's
timings are not quoted. A hit "reaches the history" when the cached count exceeds
the static head.

These runs have no cache salt. Every history entry and state message is generated
from the session id, so two sessions share the static head and nothing after it.

| Qwen3-1.7B | FIFO: cached share | FIFO: hit reaches the history | Batches of 20: cached share | Batches of 20: hit reaches the history |
|---|---|---|---|---|
| vLLM 0.35.0 | 52.3% | 0 of 120 | 87.8% | 108 of 120 |
| SGLang 1.0.1 | 53.2% | 0 of 120 | 88.4% | 108 of 120 |
| llama.cpp 1.2.0, without `--cache-reuse` | 53.2% | 0 of 120 | 88.4% | 108 of 120 |
| llama.cpp 1.2.0, `--cache-reuse 256` | 91.5% | 120 of 120 | 90.6% | 120 of 120 |

Without `--cache-reuse` all three engines match from the first token only. Two
consecutive FIFO prompts share their first 3,188 or 3,189 tokens. SGLang and
llama.cpp report that number, and vLLM reports it rounded down to a 64-token
block (3,136), which is the whole difference in the cached share. On SGLang the
median time to first token was 349 ms under FIFO and 91 ms under batches of 20,
with the attention and sampling kernels listed below, which are not its defaults.

`--cache-reuse N` makes llama-server look for chunks of at least N tokens that
are in its cache at another position and shift them. Under FIFO it then processes
only the two new entries and the state message: 513 tokens per call against 2,810
without the flag. The call right after a batch cut reuses the surviving history
too, so with the flag FIFO does slightly better than batches and there is nothing
for batching to fix. The option is off by default (`--cache-reuse 0`). The model's
output was not compared with and without it.

| Qwen3.5-2B (hybrid) | FIFO: cached share | FIFO: hit reaches the history | Batches of 20: cached share | Batches of 20: hit reaches the history |
|---|---|---|---|---|
| vLLM 0.35.0 | 47.0% | 0 of 120 | 83.6% | 108 of 120 |
| SGLang 1.0.1 | 52.0% | 0 of 120 | 78.0% | 96 of 120 |
| llama.cpp 1.2.0, without `--cache-reuse` | 52.6% | 0 of 120 | 87.0% | 108 of 120 |
| llama.cpp 1.2.0, `--cache-reuse 256` | 52.6% | 0 of 120 | 87.1% | 108 of 120 |

On the hybrid model llama-server turns the option off when it loads the model and
logs `cache_reuse is not supported by this context, it will be disabled`, so the
last row is a second run of the configuration above it. The linear-attention layers keep one running
state and no per-token entries, so there is nothing in them to shift.

This is one layout per engine, and section 3 shows that on vLLM the number of
calls a cut costs changes with the layout. In this layout:

- SGLang (`hybrid_cache_checkpoints_level` 2 and `mamba_track_interval` 256, its
  defaults) reported no cached tokens on the first call after every cut and
  3,264 on the second, which is the head rounded down to a multiple of 64, like
  every cached count it reported for this model. A cut cost two calls, and the
  first of them reprocessed the head as well: 12 of 120 calls with no cached
  tokens. Under FIFO it reported no cached tokens on call 21 of each session, the
  first call after the history reaches the cap, and 3,264 on every call after
  that.
- llama.cpp resumes from saved copies of the state, which it calls context
  checkpoints (`--ctx-checkpoints 32`, the default). Call 21 of each session had
  no cached tokens under both policies. After that a batch cut cost one call,
  which resumed from the head (3,302 tokens), and FIFO resumed from the head on
  every call.

I have not traced in either engine's code why call 21 starts from nothing.

Server commands. SGLang: `python -m sglang.launch_server --model-path <model>
--enable-cache-report --context-length 16384 --attention-backend triton
--sampling-backend pytorch --mem-fraction-static 0.76` (0.82 and
`--max-running-requests 4` for Qwen3.5-2B). The two backend flags avoid kernels
that need a CUDA compiler at startup, and the memory fraction is raised because
the default left room for 1,633 tokens in the KV cache on this card. llama.cpp:
`llama-server -m <file>.gguf -c 16384 -np 1 -ngl 99`, with the Q8_0 files from
`Qwen/Qwen3-1.7B-GGUF` and `unsloth/Qwen3.5-2B-GGUF`.

vLLM served Qwen3.5-2B with `--language-model-only`. SGLang's option of that name
does not support this model, so there it ran with the vision encoder loaded. The
prompts are the same within one token.

SGLang leaves the tool definitions out of the prompt when a request has
`tool_choice: "none"`, which is what `run.py` sends by default: the head-only
request came out at 1,632 tokens against 3,191. The SGLang runs above use
`--tool-choice auto`, which gives the same prompt as on the other two engines,
within one token per call.

## What these runs establish, and what they do not

They establish the mechanism on vLLM in two versions, and its core (section 8)
on SGLang and on llama.cpp without `--cache-reuse`: with a prefix cache
that matches from the first token, FIFO trimming reuses the static head and
nothing else, and batch trimming restores the hit on a predictable share of
calls, with one more lost call per cut on a hybrid model when a block boundary
falls badly, and more when less than a block of history survives the cut.

They do not establish anything about hosted APIs (none was run), about behaviour
under load (one client; eviction never removed a block the next call needed,
except possibly the six calls in section 3), about latency on other models or
machines, about engines other than these three, or about real agent traffic, where entry sizes
vary and the model's own output is part of the history.
