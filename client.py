"""Client for any OpenAI-compatible chat endpoint (vLLM, OpenAI, the bundled mock).

Measures what the server reports: prompt tokens, cached tokens, and time to first
token. vLLM needs `--enable-prompt-tokens-details` to report cached tokens.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import httpx
from openai import OpenAI


@dataclass
class CallResult:
    prompt_tokens: int
    cached_tokens: int
    ttft_s: float | None
    total_s: float


class Endpoint:
    def __init__(self, base_url: str, model: str | None = None, api_key: str = "EMPTY",
                 cache_salt: bool = False, timeout: float = 300.0, tool_choice: str = "none"):
        self.base_url = base_url.rstrip("/")
        self.client = OpenAI(base_url=self.base_url, api_key=api_key, timeout=timeout)
        self.model = model or self.client.models.list().data[0].id
        # vLLM extension: requests with different salts never share cache blocks.
        self.cache_salt = cache_salt
        # "none" keeps the model from calling a tool. SGLang leaves the tool definitions
        # out of the prompt for "none", so runs against it use "auto".
        self.tool_choice = tool_choice
        self._http = httpx.Client(timeout=timeout)

    def call(self, messages: list[dict], tools: list[dict] | None = None, *,
             max_tokens: int = 8, salt: str | None = None) -> CallResult:
        kwargs = dict(model=self.model, messages=messages, max_tokens=max_tokens,
                      temperature=0, stream=True, stream_options={"include_usage": True})
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = self.tool_choice
        if salt is not None and self.cache_salt:
            kwargs["extra_body"] = {"cache_salt": salt}
        t0 = time.perf_counter()
        ttft = None
        usage = None
        for chunk in self.client.chat.completions.create(**kwargs):
            if ttft is None and chunk.choices:
                delta = chunk.choices[0].delta
                if delta and (delta.content or getattr(delta, "reasoning_content", None)
                              or getattr(delta, "reasoning", None)):
                    ttft = time.perf_counter() - t0
            if chunk.usage is not None:
                usage = chunk.usage
        total = time.perf_counter() - t0
        if usage is None:
            raise RuntimeError("server sent no usage block; cached tokens cannot be read")
        details = usage.prompt_tokens_details
        cached = (details.cached_tokens or 0) if details is not None else 0
        return CallResult(usage.prompt_tokens, cached, ttft, total)

    def tokenize(self, messages: list[dict], tools: list[dict] | None = None) -> list[int] | None:
        """Token ids of the rendered prompt via vLLM's /tokenize, or None if the server
        has no such route. Used to compute the exact shared prefix of two requests."""
        root = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        body = {"model": self.model, "messages": messages, "add_generation_prompt": True}
        if tools:
            body["tools"] = tools
        try:
            r = self._http.post(root + "/tokenize", json=body)
            r.raise_for_status()
            return r.json()["tokens"]
        except (httpx.HTTPError, KeyError, ValueError):
            return None

    def server_version(self) -> str | None:
        """The engine's version from vLLM's /version route, or None if the server has none."""
        root = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        try:
            r = self._http.get(root + "/version")
            r.raise_for_status()
            return str(r.json()["version"])
        except (httpx.HTTPError, KeyError, ValueError, TypeError):
            return None


def common_prefix(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n
