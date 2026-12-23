## vllm035-qwen3-1.7b-e4

### trim — Qwen/Qwen3-1.7B

History grows by 4 entries per call, cap 40, bulk batch 20; 1 session(s) x 80 calls. Static head: 3,191 prompt tokens, 3,136 cached when sent twice. Cached-token step: 64.

| Policy | Prompt tokens per call | Served from cache | Calls whose hit reaches the history | Predicted | Tokens processed per call | Time to first token, median | mean | p95 |
|---|---|---|---|---|---|---|---|---|
| bulk | 5,534 | 83.5% | 56 of 70 | 80% | 916 | 91 ms | 109 ms | 186 ms |

All columns are for calls after the history has reached the cap (call 11 onwards).

Shared prefix with the previous call minus reported cached tokens: median 43, max 61 tokens.

