"""The smallest LLM interface: text in, text out.

Memory consolidation, LLM-as-judge evals and the agent runtime all need "ask a
model something", and nothing more. Keeping that one method here means those
packages never depend on each other, and any provider works for all of them.

    llm = llms.from_config(config.section("llm"))
    answer = llm.complete("Summarise this", system="Be brief")

Built-in backends (HTTP via the standard library, so no SDK is needed):

| name           | what it is                                                       |
|----------------|------------------------------------------------------------------|
| echo           | offline stand-in that repeats the prompt                         |
| scripted       | offline, returns replies from a list in order (tests and demos)  |
| openai_compat  | any OpenAI-compatible chat API: OpenAI, Ollama, OpenRouter, vLLM |
| anthropic      | the Anthropic Messages API                                       |
"""

from __future__ import annotations

import json
import os
import urllib.request
from collections.abc import Callable, Iterable
from typing import Protocol, runtime_checkable

from swapkit.core.registry import Registry


@runtime_checkable
class LLM(Protocol):
    def complete(self, prompt: str, system: str | None = None) -> str:
        """Return the model's reply to `prompt`."""
        ...


llms: Registry[LLM] = Registry("llm", protocol=LLM)


class EchoLLM:
    """Offline stand-in that repeats the prompt back."""

    def __init__(self, prefix: str = "echo: "):
        self.prefix = prefix

    def complete(self, prompt: str, system: str | None = None) -> str:
        return f"{self.prefix}{prompt}"


class ScriptedLLM:
    """Offline model that returns the given replies in order, then repeats the last one."""

    def __init__(self, replies: Iterable[str] = ("ok",)):
        self.replies = list(replies) or ["ok"]
        self.prompts: list[tuple[str, str | None]] = []  # what it was asked, for tests

    def complete(self, prompt: str, system: str | None = None) -> str:
        self.prompts.append((prompt, system))
        index = min(len(self.prompts) - 1, len(self.replies) - 1)
        return self.replies[index]


def post_json(url: str, body: dict, headers: dict[str, str], timeout: float) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json", **headers},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        return json.loads(response.read())


class OpenAICompatLLM:
    """Any OpenAI-compatible chat completions API (OpenAI, Ollama, OpenRouter, vLLM)."""

    def __init__(
        self,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout: float = 120.0,
    ):
        self.model, self.base_url = model, base_url.rstrip("/")
        self.api_key_env, self.temperature = api_key_env, temperature
        self.max_tokens, self.timeout = max_tokens, timeout

    def complete(self, prompt: str, system: str | None = None) -> str:
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        key = os.environ.get(self.api_key_env, "") if self.api_key_env else ""
        reply = post_json(
            f"{self.base_url}/chat/completions",
            {
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            },
            {"authorization": f"Bearer {key}"} if key else {},
            self.timeout,
        )
        return reply["choices"][0]["message"]["content"] or ""


class AnthropicLLM:
    """The Anthropic Messages API (key read from ANTHROPIC_API_KEY by default)."""

    def __init__(
        self,
        model: str,
        api_key_env: str = "ANTHROPIC_API_KEY",
        base_url: str = "https://api.anthropic.com",
        max_tokens: int = 1024,
        timeout: float = 120.0,
    ):
        self.model, self.api_key_env = model, api_key_env
        self.base_url, self.max_tokens, self.timeout = base_url.rstrip("/"), max_tokens, timeout

    def complete(self, prompt: str, system: str | None = None) -> str:
        key = os.environ.get(self.api_key_env)
        if not key:
            raise RuntimeError(f"{self.api_key_env} is not set")
        body: dict = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            body["system"] = system
        reply = post_json(
            f"{self.base_url}/v1/messages",
            body,
            {"x-api-key": key, "anthropic-version": "2023-06-01"},
            self.timeout,
        )
        return "".join(part.get("text", "") for part in reply.get("content", []))


def extract_json(text: str) -> dict:
    """The JSON object in a model reply, which may have text or a code fence around it."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object found")
    try:
        found = json.loads(text[start : end + 1])
    except json.JSONDecodeError as error:
        raise ValueError(f"bad JSON: {error}") from None
    if not isinstance(found, dict):
        raise ValueError("expected a JSON object")
    return found


def ask_json[T](
    llm: LLM,
    prompt: str,
    check: Callable[[dict], T],
    system: str | None = None,
    attempts: int = 2,
) -> T:
    """Ask for a JSON object that `check` accepts, retrying with the reason when it does not.

    `check` returns the validated result or raises ValueError, whose message is shown to
    the model on the next try. Raises ValueError when every attempt fails.
    """
    asked, problem = prompt, ""
    for _ in range(attempts):
        try:
            return check(extract_json(llm.complete(asked, system=system)))
        except ValueError as error:
            problem = str(error)
            asked = f"{prompt}\nYour previous reply was rejected: {problem}. Reply with valid JSON."
    raise ValueError(f"model reply invalid: {problem}")
