# A sliding-window history breaks your agent's prefix cache

*A known problem and its known fix, measured call by call on vLLM, and what changes on a hybrid model.*

---

On a production agent at work I found that a sliding window defeats prefix caching for the history. The window keeps the last N entries (messages, tool calls, tool results) and drops the oldest when a new one arrives. After the first drop, only what sits in front of the history can come from cache, usually the system prompt and the tool definitions, and that holds until the session ends.

I've left that system's data out and reproduced the effect on a home GPU with vLLM 0.35.0, two small Qwen models and a scripted session, so every measurement below can be rerun. With a 40-entry window on Qwen3-1.7B, the cached part of the prompt ended after the system prompt and the tools, 52% of the prompt, on all 120 calls I measured after the window filled. When I dropped 20 entries at once and then left the history alone until it filled again, 9 calls in 10 reused some history and 88% of the prompt came from cache. I then raised the limit from 40 to 50 entries, which shows the model as much history on average as the sliding window does. Compared with the sliding window, that run had 75% fewer prompt tokens to process per call, and its median time to first token was 86 ms instead of 284 ms.

SGLang and llama.cpp's server gave the same result on the sliding-window test, except when I started llama.cpp with a flag that shifts its cache. OpenAI, Anthropic and Google document the same prefix-matching rule, but I haven't run this against their APIs.

![Cached and processed prompt tokens per call under three history policies, Qwen3-1.7B on vLLM 0.35.0](results/vllm035-qwen3-1.7b/figures/trim.png)

*Averaged over three sessions. "Static head" is the system prompt plus the tools.*

KoboldCpp shipped the fix in 2023 as [Smart Context](https://github.com/LostRuins/koboldcpp/wiki#what-is-smart-context). In 2024 Cline replaced its sliding window with a cut of half the conversation, in a commit titled ["Improve sliding window algorithm to not break prompt cache so often"](https://github.com/cline/cline/commit/a160e8d67bc809ee5de3773f3926c5f7d47b390d). It is still easy to end up with a window that trims on every call. AutoGen's [`BufferedChatCompletionContext`](https://microsoft.github.io/autogen/stable/reference/python/autogen_core.model_context.html) is one, and so is `truncation: "auto"` in OpenAI's APIs once a conversation no longer fits. This post adds the call-by-call measurement on an open engine and the case of a hybrid model, one that mixes attention layers with linear-attention layers, where the history can be reused less often than the batch size predicts.

## Why one dropped entry loses the cache for the whole history

The work a model does on a token depends on every token before it. Prefix caching keeps the results of that work (the KV cache) and reuses them when a new request starts with exactly the same tokens as an earlier one. The match runs from the first token and stops at the first difference, even if everything after it is identical again.

An agent prompt usually starts with the parts that don't change between calls, the system prompt and the tool definitions, in an order set by the API or the chat template. I'll call that the static head. Then comes the history, then whatever is rebuilt on every call, such as a state snapshot.

![What the cache can reuse from the previous request, in three cases](figures/prefix-reuse.png)

While the window is filling, each prompt is the previous one with the new entries inserted before the state, and everything up to them comes from cache. Once the window is full, consecutive prompts look like this:

```
call k
[head] [e3 e4 e5 ... e42] [state]

call k+1
[head] [e5 e6 e7 ... e44] [state]
        ^ first token that differs
```

Entries e5 to e42 are byte for byte the same in both prompts, but in the second they start about 120 tokens earlier, because two entries of about 60 tokens each are gone from the front. The engine compares tokens and knows nothing about message boundaries, so it sees two prompts that diverge right after the static head. The same happens on every later call.

I think this is easy to miss because the static head still hits, and 52% is a plausible cached share for a multi-turn agent. To see the problem, plot cached tokens per call over one long session instead of looking at an average. The line climbs while the window fills, then goes flat at about the size of your system prompt plus tools. The number to plot is `usage.prompt_tokens_details.cached_tokens` in the Chat Completions format (vLLM reports it when started with `--enable-prompt-tokens-details`), `usage.input_tokens_details.cached_tokens` in OpenAI's Responses API and `usage.cache_read_input_tokens` in Anthropic's API.

A per-call change in front of the history ends the match even earlier (the bottom row of the figure). In a separate run that sent one request repeatedly, changing one value in the first tool's description took the cached share from 99.7% to 33.5% on Qwen3-1.7B, whose chat template puts the system prompt first, and from 98.5% to zero on Qwen3.5-2B, whose template puts the tools first.

## The measurement

The static head is ten tool definitions and a system prompt, about 3,200 tokens. Each call adds two history entries of about 60 tokens each (an observation and an action), and each prompt ends with a fresh state message of about 400 tokens that isn't kept. The window holds 40 entries (the cap) and is full at call 20. The actions are scripted and I throw away the 8 tokens I ask the model for. Only the trimming policy changes the shape of the requests.

I ran three policies: no trimming as a control, the sliding window (FIFO from here on) and batch trimming, described in the next section. Each got three sessions of 60 calls on vLLM 0.35.0 with Qwen3-1.7B on an 8 GB RTX 4060 Ti, one request at a time. The server ran with `--enforce-eager` (no CUDA graphs, no compilation), which makes the absolute times slow. I measured time to first token at the client, on the same machine as the server. In my first series, on vLLM 0.33, the client went through an SSH tunnel, and on 28 of 120 FIFO calls the first token arrived within 20 ms of the last one, though the 8-token reply takes over 100 ms to generate. I dropped the timings from that series.

One FIFO session around the call where the window fills (`prompt` and `cached` are token counts):

```
call  entries  prompt  cached
  18       36   5,743   5,184
  19       38   5,864   5,312
  20       40   5,985   5,440
  21       40   5,987   3,136
  22       40   5,989   3,136
  23       40   5,991   3,136
```

From call 21 on, consecutive prompts share only their first 3,188 or 3,189 tokens, which is the static head. vLLM 0.35 caches in blocks of 64 tokens by default, so it reports 3,136, the head rounded down to a block boundary.

Results for the calls after the window has filled:

| Policy | Prompt tokens per call | Served from cache | Calls that reused some history | Tokens processed per call | Median time to first token |
|---|---|---|---|---|---|
| No trimming | 8,467 and growing | 93.6% | 120 of 120 | 542 | 98 ms |
| FIFO, cap 40 | 5,997 | 52.3% | 0 of 120 | 2,861 | 284 ms |
| Batches of 20, cap 40 | 5,453 | 87.8% | 108 of 120 | 663 | 81 ms |
| Batches of 20, cap 50 | 6,071 | 88.1% | 162 of 180 | 725 | 86 ms |

"Tokens processed" counts the prompt tokens that didn't come from the cache. The three sessions had different text and still came out within one token of each other on every call. I'd read the 120 calls as 40 positions measured three times. No trimming is there only as an upper bound on the cached share. Its prompt grows by about 120 tokens on every call, and it is slower than the batch rows although it processes fewer tokens, because those tokens attend over a longer cached prefix. The last row is a separate run with a cap of 50 (three sessions of 85 calls), which I get to below.

The zero in the FIFO row carries over to other prompts, but the 52% is just the head's share of my prompt. In a second run, with entries of about 400 tokens and a cap of 20, the head was 27% of the prompt, and FIFO processed 8,649 tokens per call where batches of 10 processed 2,067.

## Trimming in batches

Let the history go over the cap, cut a batch of old entries at once, and leave it alone until it goes over again.

```python
class History:
    def __init__(self, cap, batch):
        assert 0 < batch < cap
        self.cap, self.batch = cap, batch
        self.entries = []   # message dicts, oldest first

    def append(self, entry):
        self.entries.append(entry)
        if len(self.entries) > self.cap:
            del self.entries[:self._cut()]

    def _cut(self):
        cut = self.batch
        # a tool call goes together with its results
        while cut < len(self.entries) and self.entries[cut]["role"] == "tool":
            cut += 1
        assert cut < len(self.entries), "tool results outnumber cap - batch"
        return cut
```

The same calls under the batch policy, with a cap of 40 and a batch of 20:

```
call  entries  prompt  cached
  20       40   5,985   5,440
  -- 20 entries cut --
  21       22   4,906   3,136
  22       24   5,027   4,480
  23       26   5,148   4,608
  ...
  30       40   5,995   5,440
  -- 20 entries cut --
  31       22   4,906   3,136
  32       24   5,027   4,480
```

Between cuts the history only grows, so each call reuses the previous prompt's head and history. The call right after a cut misses the history, as every FIFO call does.

Say the agent adds `added` entries per LLM call (two if it stores a tool call and its result) and a cut removes `batch` of them. A cut then comes once every `batch / added` calls and one call per cycle misses, so `1 - added / batch` of the calls should reuse some history (the KoboldCpp wiki makes the same point). On Qwen3-1.7B the count matched in all four settings I tried, each with a cap of 40: batches of 10, 20 and 40 with two entries per call, and a batch of 20 with four. On a deterministic workload this only confirms that vLLM behaves as the formula predicts. A batch of 40 equals the cap, which the class above rejects. The runs compute the same window from the call number, without the class, and the repository's self-check confirms that the two agree.

The `while` loop keeps a cut from leaving a tool result without its call. The model would get a result for a call it no longer sees, and Anthropic's [tool-use guide](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls) requires each tool result to directly follow its call. In the Chat Completions format a tool result is a message with the role `tool`, so results whose call falls inside the cut go with it. A group of results therefore can't be larger than `cap - batch`, which the second assert checks. In other formats, move the cut to a boundary the API accepts.

Keep the task as a fixed first message in front of the history. Inside the history it would get cut sooner or later, and in front of it the conversation still opens on a user turn, which some chat templates require. The cap counts entries. If you also need a token budget, make it trigger the same batch cut, or you are back to shifting the history on every call.

## What batching costs

With a cap of 40 and a batch of 20, the window swings between 22 and 40 entries and averages 31, while FIFO always holds 40. If the cap is there because the context is limited, you have to accept the smaller window. If it is there to bound cost or latency, raise it by about half the batch. At a cap of 50, the window runs from 32 to 50 entries and averages 41. The prompt is then 1% longer than FIFO's on average and 11% longer at its peak, and the model still has 75% fewer tokens to process (the last row of the first table). My workload is scripted and can't show whether an agent makes worse decisions when its window keeps changing size.

The call right after a cut is the expensive one, so the tail improves less than the median. At a cap of 50, the 95th percentile of time to first token was 239 ms and FIFO's was 313 ms. The medians were 86 ms and 284 ms. These times are for a 1.7B model on an 8 GB card in eager mode and cover only prompt processing. Only the token counts carry over to other hardware.

My cost figure is a calculation and covers input tokens only. If cached tokens are billed at a tenth of the normal rate, the cap-50 policy costs 60% less than FIFO, before any surcharge for cache writes.

## On a hybrid model a cut can cost more than one call

Qwen3.5-2B is a hybrid. Six of its 24 layers use regular attention, and the other 18 use linear attention (Gated DeltaNet), which carries one running state through the text. The engine can resume those layers only from a position where it saved a copy of that state, a checkpoint. vLLM's scheduler ([`_mamba_block_aligned_split`](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L586)) saves one checkpoint at the last block boundary of the prompt and another at the block boundary where the request stops matching the cache. For this model a block has to be big enough to hold a checkpoint, which makes it 576 tokens on vLLM 0.35 (544 on 0.33). For Qwen3-1.7B it is 64.

I misread this at first. My first runs were on 0.33, where with my default sizes every cut cost two calls, and I took that for a property of hybrid models. Then 0.35 lost one call per cut on the same workload.

The outcome depends on where a block boundary falls. The first call after a cut saves its checkpoint at the last block boundary of its prompt. If that boundary lies inside the per-call state message, which the next call doesn't share, the next call has no checkpoint inside the history to resume from, and the cut costs two calls. That is what happened with my default sizes on 0.33. On 0.35, the boundary fell 28 tokens before the end of the history.

To see which outcome is typical, I changed only the length of the system prompt, which shifts everything after it relative to the block boundaries, and ran the batch policy on both versions, 12 layouts in all. The table shows the share of calls that reused some history. With a batch of 20 and two entries per call, the expected share is 90% in every cell.

| System prompt length (words) | 1,500 | 1,600 | 1,700 | 1,800 | 1,900 | 2,000 |
|---|---|---|---|---|---|---|
| vLLM 0.33.0, block 544 | 80% | 80% | 80% | 80% | 90% | 87% |
| vLLM 0.35.0, block 576 | 80% | 90% | 90% | 80% | 80% | 80% |

*One session of 80 calls (six cuts) per cell, three sessions of 60 for 1,600 words, my default. The 87% cell went from one miss per cut to two after its fourth cut.*

Two misses per cut is the usual outcome and happened in 8 of the 12 layouts. The drop from 90% to 80% overstates what the second miss costs. On 0.35, the two layouts with one miss per cut processed 914 and 1,014 tokens per call, and the four with two misses processed 1,009 to 1,054. The larger cost is paid on every hit, where this model resumes up to a block short of the shared prefix (about 270 tokens short on average). FIFO processed 3,243 tokens per call in the default layout.

A batch equal to the cap leaves two entries after a cut. In that setting the hybrid missed on five calls per cut on 0.33 and on two on 0.35, so keep more than a block of history after each cut.

Section 3 of the repository's [RESULTS.md](https://github.com/alekseiprikhodko/prefix-cache-experiments/blob/main/RESULTS.md) has a rule that reproduces the cached count vLLM reported for this model on 3,269 of 3,275 calls. vLLM reported nothing cached on the other six, which looks like eviction (the cache on this card is small), but I haven't confirmed it. The same section has a pair of server flags, `--max-num-batched-tokens 576` with `--prefix-cache-retention-interval 576`, that removed the second miss in the 1,800-word layout: 54 of 60 calls reused history instead of 48, and the median time to first token went from 90 ms to 97 ms.

## Other engines

I reran the main experiment on SGLang 1.0.1 (same GPU) and on the server from llama.cpp 1.2.0 with its default cache flags (a laptop, 8-bit GGUF files). On Qwen3-1.7B both had the same hit counts as vLLM. Under FIFO, neither had a hit past the head on any of the 120 calls after the window had filled, and with batches of 20 both reused history on 108 of 120.

llama.cpp's server can skip the reprocessing. Started with `--cache-reuse 256`, it shifts cached chunks to their new positions, and in the same sessions it reused the history on all 120 FIFO calls. It had 513 prompt tokens left to process per call, down from 2,810 without the flag (vLLM's 2,861 is the same prompt with the head rounded down to a block). With the flag on, the sliding window cost no reprocessing on Qwen3-1.7B and batching had nothing to save. The flag is off by default, and I didn't compare the model's output with and without it. I haven't run KoboldCpp, but its wiki says [Context Shifting](https://github.com/LostRuins/koboldcpp/wiki#what-is-contextshift) works the same way and is on by default, and that outputs may differ with it.

The flag changed nothing on the hybrid Qwen3.5-2B, because llama.cpp turns it off when it loads that model. I ran both engines on the hybrid only in the default layout. A cut cost one call on llama.cpp and two on SGLang, and on SGLang the first of the two had nothing cached, not even the head (section 8 of RESULTS.md).

## Caveats

For the hosted APIs I rely on their documentation. OpenAI's [prompt caching guide](https://developers.openai.com/api/docs/guides/prompt-caching#preserve-conversation-history) tells you to append new messages: "Summarization, compaction, or context truncation can change the prefix and reset cache reuse." Every provider has a minimum cacheable size, from 512 to 4,096 tokens depending on the model, and in Anthropic's API caching is also opt-in.

All of this assumes the history is working memory, where the agent needs the recent past and nothing breaks when call 3 is gone. If old entries hold things the agent needs later, dropping them is wrong whatever it does for the cache, and you want summarization or a memory store with retrieval.

With a single client, no other session competed for the cache, as it would under real traffic. My entries are all the same size, unlike real ones.

## Code and data

The scripts, the raw per-call results and a script that recomputes every number in this post from them are in [prefix-cache-experiments](https://github.com/alekseiprikhodko/prefix-cache-experiments). The README lists the command behind every run, SGLang and llama.cpp included. The main experiment is:

```bash
pip install vllm==0.35.0
```

```bash
vllm serve Qwen/Qwen3-1.7B \
  --enable-prompt-tokens-details \
  --enforce-eager \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.8
```

```bash
python run.py trim --cache-salt \
  --label my-run --sessions 3 \
  --base-url http://localhost:8000/v1
```

```bash
python analyze.py my-run
```

The `--cache-salt` flag keeps one run from hitting blocks cached by another, and `python selfcheck.py` tests the scripts against a mock server without a GPU.

## Related reading

OpenAI's Realtime API has a [`retention_ratio`](https://developers.openai.com/api/docs/guides/voice-latency-cost) setting, which drops more than necessary so that the next truncation comes later. Anthropic's context editing has [`clear_at_least`](https://platform.claude.com/docs/en/build-with-claude/context-editing), which skips a clearing that would free too little to be worth breaking the cache. OpenAI's [Prompt Caching 201](https://developers.openai.com/cookbook/examples/prompt_caching_201) cookbook charts the cost of per-turn truncation against `retention_ratio`. [Fu et al.](https://arxiv.org/abs/2610.28577) (October 2026) remove tokens inside the KV cache, so the rest isn't reprocessed. [TokenPilot](https://arxiv.org/abs/2606.17016) (Xu et al., June 2026) evicts on a batch schedule and plots cache hit rate against batch size on a hosted model. [Marconi](https://arxiv.org/abs/2411.19379) (Pan et al., 2024) is the paper behind checkpoint-based prefix caching for hybrid models. For the general argument for a stable prefix, see Yichao Ji's [post on building Manus](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus) (July 2025) and Thariq Shihipar's [post on Claude Code](https://claude.dev/blog/lessons-from-building-claude-code-prompt-caching-is-everything/) (April 2026).
