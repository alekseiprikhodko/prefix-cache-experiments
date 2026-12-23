## vllm035-qwen35-2b-sys1500

### trim — Qwen/Qwen3.5-2B

History grows by 2 entries per call, cap 40, bulk batch 20; 1 session(s) x 80 calls. Static head: 3,215 prompt tokens, 2,880 cached when sent twice. Cached-token step: 576.

| Policy | Prompt tokens per call | Served from cache | Calls whose hit reaches the history | Predicted | Tokens processed per call | Time to first token, median | mean | p95 |
|---|---|---|---|---|---|---|---|---|
| bulk | 5,490 | 80.8% | 48 of 60 | 90% | 1,054 | 89 ms | 104 ms | 185 ms |

All columns are for calls after the history has reached the cap (call 21 onwards).

Shared prefix with the previous call minus reported cached tokens: median 319, max 1,678 tokens.

