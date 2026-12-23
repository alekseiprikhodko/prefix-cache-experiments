## vllm033-qwen35-2b-e4

### trim — Qwen/Qwen3.5-2B

History grows by 4 entries per call, cap 40, bulk batch 20; 1 session(s) x 80 calls. Static head: 3,315 prompt tokens, 3,264 cached when sent twice. Cached-token step: 544.

| Policy | Prompt tokens per call | Served from cache | Calls whose hit reaches the history | Predicted | Tokens processed per call | Time to first token, median | mean | p95 |
|---|---|---|---|---|---|---|---|---|
| bulk | 5,662 | 76.9% | 42 of 70 | 80% | 1,310 | 286 ms | 282 ms | 359 ms |

All columns are for calls after the history has reached the cap (call 11 onwards).

Shared prefix with the previous call minus reported cached tokens: median 131, max 1,517 tokens.

