## vllm033-qwen35-2b-batch40

### trim — Qwen/Qwen3.5-2B

History grows by 2 entries per call, cap 40, bulk batch 40; 1 session(s) x 80 calls. Static head: 3,315 prompt tokens, 3,264 cached when sent twice. Cached-token step: 544.

| Policy | Prompt tokens per call | Served from cache | Calls whose hit reaches the history | Predicted | Tokens processed per call | Time to first token, median | mean | p95 |
|---|---|---|---|---|---|---|---|---|
| bulk | 4,980 | 84.3% | 45 of 60 | 95% | 782 | 225 ms | 244 ms | 324 ms |

All columns are for calls after the history has reached the cap (call 21 onwards).

Shared prefix with the previous call minus reported cached tokens: median 244, max 533 tokens.

