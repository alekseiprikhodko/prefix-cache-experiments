## vllm035-qwen35-2b-chunk-ret

### trim — Qwen/Qwen3.5-2B

History grows by 2 entries per call, cap 40, bulk batch 20; 1 session(s) x 60 calls. Static head: 3,315 prompt tokens, 2,880 cached when sent twice. Cached-token step: 576.

| Policy | Prompt tokens per call | Served from cache | Calls whose hit reaches the history | Predicted | Tokens processed per call | Time to first token, median | mean | p95 |
|---|---|---|---|---|---|---|---|---|
| grow | 8,594 | 90.6% | 40 of 40 | 100% | 804 | 110 ms | 107 ms | 129 ms |
| fifo | 6,124 | 47.0% | 0 of 40 | 0% | 3,244 | 307 ms | 306 ms | 307 ms |
| bulk | 5,580 | 83.6% | 36 of 40 | 90% | 915 | 95 ms | 104 ms | 205 ms |

All columns are for calls after the history has reached the cap (call 21 onwards).

Shared prefix with the previous call minus reported cached tokens: median 386, max 3,305 tokens.

