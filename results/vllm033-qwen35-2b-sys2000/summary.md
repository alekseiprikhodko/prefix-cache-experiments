## vllm033-qwen35-2b-sys2000

### trim — Qwen/Qwen3.5-2B

History grows by 2 entries per call, cap 40, bulk batch 20; 1 session(s) x 80 calls. Static head: 3,715 prompt tokens, 3,264 cached when sent twice. Cached-token step: 544.

| Policy | Prompt tokens per call | Served from cache | Calls whose hit reaches the history | Predicted | Tokens processed per call | Time to first token, median | mean | p95 |
|---|---|---|---|---|---|---|---|---|
| bulk | 5,989 | 83.6% | 52 of 60 | 90% | 984 | 129 ms | 142 ms | 255 ms |

All columns are for calls after the history has reached the cap (call 21 onwards).

Shared prefix with the previous call minus reported cached tokens: median 312, max 1,794 tokens.

