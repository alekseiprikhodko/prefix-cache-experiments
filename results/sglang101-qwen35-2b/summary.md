## sglang101-qwen35-2b

### trim — Qwen/Qwen3.5-2B

History grows by 2 entries per call, cap 40, bulk batch 20; 3 session(s) x 60 calls. Static head: 3,315 prompt tokens, 3,264 cached when sent twice. Cached-token step: 64.

| Policy | Prompt tokens per call | Served from cache | Calls whose hit reaches the history | Predicted | Tokens processed per call | Time to first token, median | mean | p95 |
|---|---|---|---|---|---|---|---|---|
| grow | 8,594 | 92.2% | 120 of 120 | 100% | 671 | 130 ms | 131 ms | 144 ms |
| fifo | 6,124 | 52.0% | 0 of 120 | 0% | 2,942 | 281 ms | 287 ms | 288 ms |
| bulk | 5,580 | 78.0% | 96 of 120 | 90% | 1,225 | 115 ms | 156 ms | 435 ms |

All columns are for calls after the history has reached the cap (call 21 onwards).

