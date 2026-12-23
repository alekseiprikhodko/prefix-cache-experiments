"""A stand-in OpenAI-compatible server with a block-hash prefix cache.

It exists to test the experiment scripts without a GPU. It is NOT a measurement
target: numbers it returns show what the scripts do, and what a plain block cache
would do, and nothing about any real engine.

The cache follows the scheme vLLM documents for attention models: the prompt is
cut into full blocks of `--block-size` tokens, each block is hashed together with
the hash of the block before it, and a request reuses the longest chain of blocks
already present. A partial last block is never cached. Eviction is LRU.

    python mock_server.py --port 8011 --block-size 64
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import threading
import time
import zlib
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_TOKEN = re.compile(r"\w+|[^\w\s]")


def render(messages: list[dict], tools: list[dict] | None) -> str:
    """Tools first, inside the system turn, then the messages in order. Qwen's chat
    template puts tools in the same place, so a changed tool shifts everything."""
    parts = []
    if tools:
        parts.append("<tools>" + json.dumps(tools, sort_keys=True) + "</tools>")
    for m in messages:
        parts.append(f"<|{m['role']}|>\n{m.get('content') or ''}")
    parts.append("<|assistant|>\n")
    return "\n".join(parts)


def tokenize(text: str) -> list[int]:
    return [zlib.crc32(t.encode()) for t in _TOKEN.findall(text)]


class BlockCache:
    def __init__(self, block_size: int, capacity_blocks: int):
        self.block_size = block_size
        self.capacity = capacity_blocks
        self.blocks: OrderedDict[bytes, None] = OrderedDict()
        self.lock = threading.Lock()

    def lookup_and_store(self, tokens: list[int], salt: str = "") -> int:
        """Cached tokens for this prompt; then store all of its full blocks."""
        chain = []
        parent = hashlib.sha256(b"seed:" + salt.encode()).digest()
        for i in range(0, len(tokens) - self.block_size + 1, self.block_size):
            block = tokens[i:i + self.block_size]
            parent = hashlib.sha256(parent + repr(block).encode()).digest()
            chain.append(parent)
        with self.lock:
            hit = 0
            for h in chain:
                if h not in self.blocks:
                    break
                hit += 1
            for h in chain:
                self.blocks[h] = None
                self.blocks.move_to_end(h)
            while len(self.blocks) > self.capacity:
                self.blocks.popitem(last=False)
        return hit * self.block_size


def make_handler(cache: BlockCache, model: str, floor_s: float, per_token_s: float):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _json(self, obj, status=200):
            body = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.rstrip("/") == "/v1/models":
                self._json({"object": "list", "data": [{"id": model, "object": "model"}]})
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            tokens = tokenize(render(body["messages"], body.get("tools")))
            if self.path.rstrip("/") == "/tokenize":
                return self._json({"tokens": tokens, "count": len(tokens)})
            if self.path.rstrip("/") != "/v1/chat/completions":
                return self._json({"error": "not found"}, 404)
            cached = cache.lookup_and_store(tokens, str(body.get("cache_salt") or ""))
            time.sleep(floor_s + per_token_s * (len(tokens) - cached))
            usage = {"prompt_tokens": len(tokens), "completion_tokens": 2,
                     "total_tokens": len(tokens) + 2,
                     "prompt_tokens_details": {"cached_tokens": cached}}
            base = {"id": "mock", "object": "chat.completion.chunk", "model": model,
                    "created": int(time.time())}
            if not body.get("stream"):
                return self._json({**base, "object": "chat.completion", "usage": usage,
                                   "choices": [{"index": 0, "finish_reason": "stop",
                                                "message": {"role": "assistant", "content": "ok"}}]})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            events = [
                {**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"},
                                      "finish_reason": None}]},
                {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                {**base, "choices": [], "usage": usage},
            ]
            for e in events:
                self.wfile.write(f"data: {json.dumps(e)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            self.close_connection = True

    return Handler


def serve(port: int, block_size: int, capacity_blocks: int = 4096, model: str = "mock-block-cache",
          floor_s: float = 0.004, per_token_s: float = 2e-6) -> ThreadingHTTPServer:
    cache = BlockCache(block_size, capacity_blocks)
    server = ThreadingHTTPServer(("127.0.0.1", port),
                                 make_handler(cache, model, floor_s, per_token_s))
    server.daemon_threads = True
    return server


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", type=int, default=8011)
    ap.add_argument("--block-size", type=int, default=64)
    ap.add_argument("--capacity-blocks", type=int, default=4096)
    ap.add_argument("--floor-ms", type=float, default=4.0)
    ap.add_argument("--us-per-token", type=float, default=2.0)
    a = ap.parse_args()
    print(f"mock block cache on http://127.0.0.1:{a.port}/v1  block={a.block_size}")
    serve(a.port, a.block_size, a.capacity_blocks,
          floor_s=a.floor_ms / 1e3, per_token_s=a.us_per_token / 1e6).serve_forever()
