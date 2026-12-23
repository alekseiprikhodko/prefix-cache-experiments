## vllm035-qwen35-2b-e4

### trim — Qwen/Qwen3.5-2B

History grows by 4 entries per call, cap 40, bulk batch 20; 1 session(s) x 80 calls. Static head: 3,315 prompt tokens, 2,880 cached when sent twice. Cached-token step: 576.

| Policy | Prompt tokens per call | Served from cache | Calls whose hit reaches the history | Predicted | Tokens processed per call | Time to first token, median | mean | p95 |
|---|---|---|---|---|---|---|---|---|
| bulk | 5,659 | 78.7% | 56 of 70 | 80% | 1,207 | 97 ms | 116 ms | 197 ms |

All columns are for calls after the history has reached the cap (call 11 onwards).

Shared prefix with the previous call minus reported cached tokens: median 335, max 3,308 tokens.

