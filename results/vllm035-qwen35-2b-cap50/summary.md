## vllm035-qwen35-2b-cap50

### trim — Qwen/Qwen3.5-2B

History grows by 2 entries per call, cap 50, bulk batch 20; 3 session(s) x 85 calls. Static head: 3,315 prompt tokens, 2,880 cached when sent twice. Cached-token step: 576.

| Policy | Prompt tokens per call | Served from cache | Calls whose hit reaches the history | Predicted | Tokens processed per call | Time to first token, median | mean | p95 |
|---|---|---|---|---|---|---|---|---|
| bulk | 6,200 | 83.9% | 162 of 180 | 90% | 997 | 90 ms | 104 ms | 232 ms |

All columns are for calls after the history has reached the cap (call 26 onwards).

Shared prefix with the previous call minus reported cached tokens: median 318, max 565 tokens.

