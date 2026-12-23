## vllm035-qwen3-1.7b-batch10

### trim — Qwen/Qwen3-1.7B

History grows by 2 entries per call, cap 40, bulk batch 10; 1 session(s) x 80 calls. Static head: 3,191 prompt tokens, 3,136 cached when sent twice. Cached-token step: 64.

| Policy | Prompt tokens per call | Served from cache | Calls whose hit reaches the history | Predicted | Tokens processed per call | Time to first token, median | mean | p95 |
|---|---|---|---|---|---|---|---|---|
| bulk | 5,766 | 84.2% | 48 of 60 | 80% | 913 | 83 ms | 112 ms | 238 ms |

All columns are for calls after the history has reached the cap (call 21 onwards).

Shared prefix with the previous call minus reported cached tokens: median 44, max 62 tokens.

