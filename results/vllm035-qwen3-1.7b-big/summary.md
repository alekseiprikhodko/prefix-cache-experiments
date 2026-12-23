## vllm035-qwen3-1.7b-big

### trim — Qwen/Qwen3-1.7B

History grows by 2 entries per call, cap 20, bulk batch 10; 3 session(s) x 40 calls. Static head: 3,191 prompt tokens, 3,136 cached when sent twice. Cached-token step: 64.

| Policy | Prompt tokens per call | Served from cache | Calls whose hit reaches the history | Predicted | Tokens processed per call | Time to first token, median | mean | p95 |
|---|---|---|---|---|---|---|---|---|
| fifo | 11,785 | 26.6% | 0 of 90 | 0% | 8,649 | 951 ms | 968 ms | 1037 ms |
| bulk | 10,144 | 79.6% | 72 of 90 | 80% | 2,067 | 180 ms | 253 ms | 542 ms |

All columns are for calls after the history has reached the cap (call 11 onwards).

Shared prefix with the previous call minus reported cached tokens: median 48, max 61 tokens.

