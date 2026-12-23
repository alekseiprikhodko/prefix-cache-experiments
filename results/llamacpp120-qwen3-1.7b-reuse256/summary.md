## llamacpp120-qwen3-1.7b-reuse256

### trim — Qwen3-1.7B-Q8_0

History grows by 2 entries per call, cap 40, bulk batch 20; 3 session(s) x 60 calls. Static head: 3,191 prompt tokens, 3,190 cached when sent twice. Cached-token step: 1.

| Policy | Prompt tokens per call | Served from cache | Calls whose hit reaches the history | Predicted | Tokens processed per call | Time to first token, median | mean | p95 |
|---|---|---|---|---|---|---|---|---|
| fifo | 5,998 | 91.5% | 120 of 120 | 0% | 513 | 508 ms | 514 ms | 544 ms |
| bulk | 5,454 | 90.6% | 120 of 120 | 90% | 513 | 483 ms | 491 ms | 537 ms |

All columns are for calls after the history has reached the cap (call 21 onwards).

