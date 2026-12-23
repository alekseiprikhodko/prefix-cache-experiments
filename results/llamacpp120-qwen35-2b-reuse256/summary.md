## llamacpp120-qwen35-2b-reuse256

### trim — Qwen3.5-2B-Q8_0

History grows by 2 entries per call, cap 40, bulk batch 20; 3 session(s) x 60 calls. Static head: 3,313 prompt tokens, 3,309 cached when sent twice. Cached-token step: 1.

| Policy | Prompt tokens per call | Served from cache | Calls whose hit reaches the history | Predicted | Tokens processed per call | Time to first token, median | mean | p95 |
|---|---|---|---|---|---|---|---|---|
| fifo | 6,121 | 52.6% | 0 of 120 | 0% | 2,902 | 3085 ms | 3503 ms | 7455 ms |
| bulk | 5,577 | 87.1% | 108 of 120 | 90% | 722 | 636 ms | 845 ms | 1786 ms |

All columns are for calls after the history has reached the cap (call 21 onwards).

