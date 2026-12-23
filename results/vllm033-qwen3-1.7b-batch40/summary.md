## vllm033-qwen3-1.7b-batch40

### trim — Qwen/Qwen3-1.7B

History grows by 2 entries per call, cap 40, bulk batch 40; 1 session(s) x 80 calls. Static head: 3,191 prompt tokens, 3,184 cached when sent twice. Cached-token step: 16.

| Policy | Prompt tokens per call | Served from cache | Calls whose hit reaches the history | Predicted | Tokens processed per call | Time to first token, median | mean | p95 |
|---|---|---|---|---|---|---|---|---|
| bulk | 4,854 | 89.3% | 57 of 60 | 95% | 519 | 184 ms | 190 ms | 256 ms |

All columns are for calls after the history has reached the cap (call 21 onwards).

Shared prefix with the previous call minus reported cached tokens: median 7, max 15 tokens.

