## vllm035-qwen3-1.7b

### trim — Qwen/Qwen3-1.7B

History grows by 2 entries per call, cap 40, bulk batch 20; 3 session(s) x 60 calls. Static head: 3,191 prompt tokens, 3,136 cached when sent twice. Cached-token step: 64.

| Policy | Prompt tokens per call | Served from cache | Calls whose hit reaches the history | Predicted | Tokens processed per call | Time to first token, median | mean | p95 |
|---|---|---|---|---|---|---|---|---|
| grow | 8,467 | 93.6% | 120 of 120 | 100% | 542 | 98 ms | 100 ms | 121 ms |
| fifo | 5,997 | 52.3% | 0 of 120 | 0% | 2,861 | 284 ms | 289 ms | 313 ms |
| bulk | 5,453 | 87.8% | 108 of 120 | 90% | 663 | 81 ms | 90 ms | 174 ms |

All columns are for calls after the history has reached the cap (call 21 onwards).

Shared prefix with the previous call minus reported cached tokens: median 42, max 63 tokens.

### tools — Qwen/Qwen3-1.7B

| Tool list | Calls | Cached fraction, median | Cached tokens, min-max |
|---|---|---|---|
| static | 6 | 99.7% | 5,120-5,120 |
| dynamic | 6 | 33.5% | 1,728-1,728 |

### threshold — Qwen/Qwen3-1.7B

- Smallest prompt with a hit: 132 tokens (largest without: 0).
- Cached-token step: 64; distinct values: 64, 192, 320, 384, 512, 576, 704, 768.
- Unexpected hits on the first call of a pair: 0.

### ttft — Qwen/Qwen3-1.7B

Cold arm, least squares: TTFT = 1 ms + 82.7 ms per 1,000 prompt tokens (8 repetitions per size; a cold request has a unique first token).

| Prompt, tokens | Cached on warm call | TTFT cold, ms | TTFT warm, ms | Saved |
|---|---|---|---|---|
| 534 | 512 | 53 | 41 | 23% |
| 1,035 | 1,024 | 88 | 42 | 53% |
| 2,035 | 1,984 | 157 | 43 | 73% |
| 3,035 | 3,008 | 242 | 45 | 82% |
| 4,535 | 4,480 | 379 | 47 | 88% |

