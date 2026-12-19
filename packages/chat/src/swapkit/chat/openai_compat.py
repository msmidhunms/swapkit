"""Any OpenAI-compatible server: OpenAI, Ollama, OpenRouter, vLLM.

Tool calling needs a model that supports it (for Ollama, see the "tools" tag).
"""

from __future__ import annotations

import json
import os
import threading
import urllib.request
import uuid
from typing import Any

from swapkit.chat.base import DEFAULT_SYSTEM, OnText, Reply, Tools, check_cancel
from swapkit.core.llm import post_json


class OpenAICompatChat:
    """Any OpenAI-compatible chat completions API (OpenAI, Ollama, OpenRouter, vLLM)."""

    def __init__(
        self,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        timeout: float = 300.0,
        max_tool_rounds: int = 5,
    ):
        self.model, self.base_url = model, base_url.rstrip("/")
        self.api_key_env, self.timeout = api_key_env, timeout
        self.max_tool_rounds = max_tool_rounds
        # shortcut: conversations stay in memory until restart; evict them for long-running apps
        self._histories: dict[str, list[dict[str, Any]]] = {}

    def run(
        self,
        prompt: str,
        session_id: str | None = None,
        tools: Tools | None = None,
        system: str | None = None,
        on_text: OnText | None = None,
        cancel: threading.Event | None = None,
    ) -> Reply:
        if tools and not (tools.functions and tools.call):
            raise ValueError("openai_compat needs Tools(functions=..., call=...)")
        session_id = session_id or uuid.uuid4().hex
        start = [{"role": "system", "content": system or DEFAULT_SYSTEM}]
        history = self._histories.get(session_id, start)
        messages = [*history, {"role": "user", "content": prompt}]
        key = os.environ.get(self.api_key_env, "") if self.api_key_env else ""
        headers = {"authorization": f"Bearer {key}"} if key else {}
        input_tokens = output_tokens = 0
        for _ in range(self.max_tool_rounds + 1):
            check_cancel(cancel)
            body: dict[str, Any] = {"model": self.model, "messages": messages}
            if tools:
                body["tools"] = tools.functions
            url = f"{self.base_url}/chat/completions"
            if on_text:
                body |= {"stream": True, "stream_options": {"include_usage": True}}
                data = _streamed(url, body, headers, self.timeout, on_text, cancel)
            else:
                data = post_json(url, body, headers, self.timeout)
            check_cancel(cancel)
            message, usage = data["choices"][0]["message"], data.get("usage") or {}
            input_tokens += usage.get("prompt_tokens", 0)
            output_tokens += usage.get("completion_tokens", 0)
            messages.append(message)
            if not (tools and message.get("tool_calls")):
                break
            for call in message["tool_calls"]:
                function = call["function"]
                result = tools.call(function["name"], function["arguments"])
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
        else:
            raise RuntimeError(f"model kept calling tools after {self.max_tool_rounds} rounds")
        self._histories[session_id] = messages
        return Reply(message.get("content") or "", session_id, input_tokens, output_tokens)


def _streamed(
    url: str,
    body: dict,
    headers: dict,
    timeout: float,
    on_text: OnText,
    cancel: threading.Event | None = None,
) -> dict:
    """POST with `stream: true` and rebuild the reply as the plain call would return it."""
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json", **headers},
        method="POST",
    )
    content, calls, usage = "", {}, {}
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        for raw in response:  # server-sent events: "data: {...}" lines
            check_cancel(cancel)  # leaving the block closes the connection
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            payload = line.removeprefix("data:").strip()
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                if delta.get("content"):
                    content += delta["content"]
                    on_text(content)
                # a tool call arrives in pieces: its id and name first, then its arguments
                for piece in delta.get("tool_calls") or []:
                    function = {"name": "", "arguments": ""}
                    call = calls.setdefault(piece.get("index", 0), {"function": function})
                    call["id"] = piece.get("id") or call.get("id", "")
                    call["type"] = piece.get("type") or "function"
                    for key in ("name", "arguments"):
                        call["function"][key] += (piece.get("function") or {}).get(key) or ""
    message: dict[str, Any] = {"role": "assistant", "content": content or None}
    if calls:
        message["tool_calls"] = [calls[index] for index in sorted(calls)]
    return {"choices": [{"message": message}], "usage": usage}
