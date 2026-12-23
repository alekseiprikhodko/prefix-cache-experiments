## sglang101-qwen3-1.7b

### trim — Qwen/Qwen3-1.7B

History grows by 2 entries per call, cap 40, bulk batch 20; 3 session(s) x 60 calls. Static head: 3,191 prompt tokens, 3,190 cached when sent twice. Cached-token step: 1.

| Policy | Prompt tokens per call | Served from cache | Calls whose hit reaches the history | Predicted | Tokens processed per call | Time to first token, median | mean | p95 |
|---|---|---|---|---|---|---|---|---|
| grow | 8,468 | 94.0% | 120 of 120 | 100% | 512 | 115 ms | 122 ms | 164 ms |
| fifo | 5,998 | 53.2% | 0 of 120 | 0% | 2,810 | 349 ms | 351 ms | 365 ms |
| bulk | 5,454 | 88.4% | 108 of 120 | 90% | 633 | 91 ms | 106 ms | 215 ms |

All columns are for calls after the history has reached the cap (call 21 onwards).

