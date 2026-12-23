## vllm035-qwen35-2b-ret-batch10

### trim — Qwen/Qwen3.5-2B

History grows by 2 entries per call, cap 40, bulk batch 10; 1 session(s) x 80 calls. Static head: 3,315 prompt tokens, 2,880 cached when sent twice. Cached-token step: 576.

| Policy | Prompt tokens per call | Served from cache | Calls whose hit reaches the history | Predicted | Tokens processed per call | Time to first token, median | mean | p95 |
|---|---|---|---|---|---|---|---|---|
| bulk | 5,893 | 80.1% | 48 of 60 | 80% | 1,170 | 89 ms | 116 ms | 234 ms |

All columns are for calls after the history has reached the cap (call 21 onwards).

Shared prefix with the previous call minus reported cached tokens: median 302, max 565 tokens.

