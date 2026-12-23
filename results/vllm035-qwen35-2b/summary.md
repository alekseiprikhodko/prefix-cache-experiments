## vllm035-qwen35-2b

### trim — Qwen/Qwen3.5-2B

History grows by 2 entries per call, cap 40, bulk batch 20; 3 session(s) x 60 calls. Static head: 3,315 prompt tokens, 2,880 cached when sent twice. Cached-token step: 576.

| Policy | Prompt tokens per call | Served from cache | Calls whose hit reaches the history | Predicted | Tokens processed per call | Time to first token, median | mean | p95 |
|---|---|---|---|---|---|---|---|---|
| grow | 8,593 | 90.7% | 120 of 120 | 100% | 803 | 98 ms | 99 ms | 125 ms |
| fifo | 6,123 | 47.0% | 0 of 120 | 0% | 3,243 | 262 ms | 267 ms | 286 ms |
| bulk | 5,579 | 83.6% | 108 of 120 | 90% | 914 | 87 ms | 96 ms | 185 ms |

All columns are for calls after the history has reached the cap (call 21 onwards).

Shared prefix with the previous call minus reported cached tokens: median 386, max 3,305 tokens.

### tools — Qwen/Qwen3.5-2B

| Tool list | Calls | Cached fraction, median | Cached tokens, min-max |
|---|---|---|---|
| static | 6 | 98.5% | 5,184-5,184 |
| dynamic | 6 | 0.0% | 0-0 |

### threshold — Qwen/Qwen3.5-2B

- Smallest prompt with a hit: 636 tokens (largest without: 4,037).
- Cached-token step: 576; distinct values: 576, 1,152, 1,728, 2,304, 2,880, 3,456.
- Unexpected hits on the first call of a pair: 0.

### ttft — Qwen/Qwen3.5-2B

Cold arm, least squares: TTFT = 9 ms + 74.5 ms per 1,000 prompt tokens (8 repetitions per size; a cold request has a unique first token).

| Prompt, tokens | Cached on warm call | TTFT cold, ms | TTFT warm, ms | Saved |
|---|---|---|---|---|
| 538 | 0 | 54 | 54 | 0% |
| 1,039 | 576 | 87 | 52 | 40% |
| 2,039 | 1,728 | 152 | 54 | 65% |
| 3,039 | 2,880 | 233 | 55 | 76% |
| 4,539 | 4,032 | 347 | 57 | 84% |

