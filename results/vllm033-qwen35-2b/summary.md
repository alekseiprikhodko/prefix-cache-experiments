## vllm033-qwen35-2b

### trim — Qwen/Qwen3.5-2B

History grows by 2 entries per call, cap 40, bulk batch 20; 3 session(s) x 60 calls. Static head: 3,315 prompt tokens, 3,264 cached when sent twice. Cached-token step: 544.

| Policy | Prompt tokens per call | Served from cache | Calls whose hit reaches the history | Predicted | Tokens processed per call | Time to first token, median | mean | p95 |
|---|---|---|---|---|---|---|---|---|
| grow | 8,594 | 90.7% | 120 of 120 | 100% | 801 | 249 ms | 256 ms | 327 ms |
| fifo | 6,124 | 53.3% | 0 of 120 | 0% | 2,860 | 410 ms | 422 ms | 491 ms |
| bulk | 5,580 | 81.9% | 96 of 120 | 90% | 1,011 | 246 ms | 253 ms | 327 ms |

All columns are for calls after the history has reached the cap (call 21 onwards).

Shared prefix with the previous call minus reported cached tokens: median 164, max 1,374 tokens.

### tools — Qwen/Qwen3.5-2B

| Tool list | Calls | Cached fraction, median | Cached tokens, min-max |
|---|---|---|---|
| static | 6 | 93.0% | 4,896-4,896 |
| dynamic | 6 | 0.0% | 0-0 |

### threshold — Qwen/Qwen3.5-2B

- Smallest prompt with a hit: 637 tokens (largest without: 1,638).
- Cached-token step: 544; distinct values: 544, 1,088, 1,632, 2,176, 2,720, 3,264, 3,808.
- Unexpected hits on the first call of a pair: 0.

### ttft — Qwen/Qwen3.5-2B

Cold arm, least squares: TTFT = 111 ms + 92.5 ms per 1,000 prompt tokens (8 repetitions per size; a cold request has a unique first token).

| Prompt, tokens | Cached on warm call | TTFT cold, ms | TTFT warm, ms | Saved |
|---|---|---|---|---|
| 539 | 0 | 155 | 155 | 0% |
| 1,040 | 544 | 204 | 155 | 24% |
| 2,040 | 1,632 | 281 | 154 | 45% |
| 3,040 | 2,720 | 377 | 171 | 54% |
| 4,540 | 4,352 | 522 | 169 | 68% |

