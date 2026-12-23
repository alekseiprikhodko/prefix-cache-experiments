## vllm035-qwen3-1.7b-cap50

### trim — Qwen/Qwen3-1.7B

History grows by 2 entries per call, cap 50, bulk batch 20; 3 session(s) x 85 calls. Static head: 3,191 prompt tokens, 3,136 cached when sent twice. Cached-token step: 64.

| Policy | Prompt tokens per call | Served from cache | Calls whose hit reaches the history | Predicted | Tokens processed per call | Time to first token, median | mean | p95 |
|---|---|---|---|---|---|---|---|---|
| bulk | 6,071 | 88.1% | 162 of 180 | 90% | 725 | 86 ms | 100 ms | 239 ms |

All columns are for calls after the history has reached the cap (call 26 onwards).

Shared prefix with the previous call minus reported cached tokens: median 33, max 63 tokens.

