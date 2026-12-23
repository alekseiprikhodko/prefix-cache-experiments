## vllm033-qwen3-1.7b

### trim — Qwen/Qwen3-1.7B

History grows by 2 entries per call, cap 40, bulk batch 20; 3 session(s) x 60 calls. Static head: 3,191 prompt tokens, 3,184 cached when sent twice. Cached-token step: 16.

| Policy | Prompt tokens per call | Served from cache | Calls whose hit reaches the history | Predicted | Tokens processed per call | Time to first token, median | mean | p95 |
|---|---|---|---|---|---|---|---|---|
| grow | 8,466 | 93.9% | 120 of 120 | 100% | 517 | 207 ms | 216 ms | 285 ms |
| fifo | 5,996 | 53.1% | 0 of 120 | 0% | 2,812 | 428 ms | 424 ms | 487 ms |
| bulk | 5,452 | 88.3% | 108 of 120 | 90% | 639 | 195 ms | 205 ms | 270 ms |

All columns are for calls after the history has reached the cap (call 21 onwards).

Shared prefix with the previous call minus reported cached tokens: median 5, max 15 tokens.

### tools — Qwen/Qwen3-1.7B

| Tool list | Calls | Cached fraction, median | Cached tokens, min-max |
|---|---|---|---|
| static | 6 | 99.7% | 5,120-5,120 |
| dynamic | 6 | 33.9% | 1,728-1,744 |

### threshold — Qwen/Qwen3-1.7B

- Smallest prompt with a hit: 131 tokens (largest without: 0).
- Cached-token step: 16; distinct values: 112, 208, 320, 416, 512, 608, 720, 816.
- Unexpected hits on the first call of a pair: 0.

### ttft — Qwen/Qwen3-1.7B

Cold arm, least squares: TTFT = 108 ms + 84.2 ms per 1,000 prompt tokens (8 repetitions per size; a cold request has a unique first token).

| Prompt, tokens | Cached on warm call | TTFT cold, ms | TTFT warm, ms | Saved |
|---|---|---|---|---|
| 533 | 512 | 171 | 77 | 55% |
| 1,034 | 1,008 | 161 | 107 | 33% |
| 2,034 | 2,016 | 288 | 82 | 72% |
| 3,034 | 3,008 | 341 | 91 | 73% |
| 4,534 | 4,512 | 499 | 90 | 82% |

