## llamacpp120-qwen35-2b

### trim — Qwen3.5-2B-Q8_0

History grows by 2 entries per call, cap 40, bulk batch 20; 3 session(s) x 60 calls. Static head: 3,313 prompt tokens, 3,309 cached when sent twice. Cached-token step: 1.

| Policy | Prompt tokens per call | Served from cache | Calls whose hit reaches the history | Predicted | Tokens processed per call | Time to first token, median | mean | p95 |
|---|---|---|---|---|---|---|---|---|
| grow | 8,592 | 94.0% | 120 of 120 | 100% | 519 | 467 ms | 477 ms | 548 ms |
| fifo | 6,122 | 52.6% | 0 of 120 | 0% | 2,903 | 2335 ms | 2446 ms | 3033 ms |
| bulk | 5,578 | 87.0% | 108 of 120 | 90% | 723 | 2080 ms | 2274 ms | 6570 ms |

All columns are for calls after the history has reached the cap (call 21 onwards).

