## vllm033-qwen35-2b-sys1700

### trim — Qwen/Qwen3.5-2B

History grows by 2 entries per call, cap 40, bulk batch 20; 1 session(s) x 80 calls. Static head: 3,415 prompt tokens, 3,264 cached when sent twice. Cached-token step: 544.

| Policy | Prompt tokens per call | Served from cache | Calls whose hit reaches the history | Predicted | Tokens processed per call | Time to first token, median | mean | p95 |
|---|---|---|---|---|---|---|---|---|
| bulk | 5,688 | 82.3% | 48 of 60 | 90% | 1,009 | 128 ms | 140 ms | 205 ms |

All columns are for calls after the history has reached the cap (call 21 onwards).

Shared prefix with the previous call minus reported cached tokens: median 254, max 1,494 tokens.

