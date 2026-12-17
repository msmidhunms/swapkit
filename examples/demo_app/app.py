"""A small app built only from swapkit packages, every part picked in settings.toml.

It answers questions about swapkit's own docs: rag finds passages, an agent
answers with a search tool, memory keeps what was asked, evals score it and voice
gives it a spoken front end.

    uv run python examples/demo_app/app.py backends          # what a Settings tab lists
    uv run python examples/demo_app/app.py set memory.backend sqlite   # what it saves
    uv run python examples/demo_app/app.py ask "How do I switch the memory backend?"
    uv run python examples/demo_app/app.py eval
    uv run python examples/demo_app/app.py voice

The app never names a backend class. Change settings.toml and it runs with
another memory store, retriever or runtime, with no code change.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

from swapkit.agents import AgentSpec, gates, memory_tools, open_runtime, runtimes, tool
from swapkit.core import Config, llms, load_config
from swapkit.eval import evaluators, load_samples, open_evals
from swapkit.memory import memories, open_memory
from swapkit.rag import Document, chunkers, embedders, open_rag, retrievers
from swapkit.voice import gates as voice_gates
from swapkit.voice import open_voice, stt, tone, tts

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# swapkit's documentation: the main README, the guides and every package README
DOCS = ["README.md", "docs/*.md", "packages/*/README.md"]

# Every swappable part and the config key that picks it, for the settings listing.
PARTS = {
    "llm.backend": llms,
    "memory.backend": memories,
    "rag.backend": retrievers,
    "rag.embedder.backend": embedders,
    "rag.chunker.backend": chunkers,
    "evals.backends": evaluators,
    "agents.runtime.backend": runtimes,
    "agents.approval.backend": gates,
    "voice.stt.backend": stt,
    "voice.tts.backend": tts,
    "voice.gate.backends": voice_gates,
}


COMMON = set("the and for are how what which does can with from that this you your".split())


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z_]{3,}", text.lower())) - COMMON


# An app can add its own backend to any registry. This offline "model" lets the
# demo run with no key: it searches once, then answers from what it found.
@llms.register("rule_based")
class RuleBasedLLM:
    """Offline demo model: calls search_docs once, then answers from the results."""

    def complete(self, prompt: str, system: str | None = None) -> str:
        task = prompt.split("Task:", 1)[-1].split("\n", 1)[0].strip()
        if "Result:" not in prompt:
            return json.dumps({"tool": "search_docs", "args": {"query": task}})
        found = prompt.rsplit("Result:", 1)[-1]
        paragraphs = [p.strip() for p in found.split("\n\n")]
        # answer from prose (sentences, list items), not from code, tables or headings
        prose = [p for p in paragraphs if len(p) > 40 and re.match(r"[A-Za-z`*-]", p)]
        prose = [p for p in prose if "```" not in p and not p.startswith("#")]
        wanted = _words(task)
        best = max(
            prose,
            key=lambda p: len(wanted & _words(p)),
            default="I found nothing about that in the docs.",
        )
        return json.dumps({"answer": best[:600]})


class DemoApp:
    def __init__(self, config: Config):
        self.config = config
        self.rag = open_rag(config.section("rag"))
        self.rag.ingest(load_docs())
        self.memory = open_memory(config.section("memory"), agent="helper")
        self.llm = llms.from_config(config.section("llm"))
        self.runtime = open_runtime(config.section("agents"), llm=self.llm)

        @tool
        def search_docs(query: str) -> str:
            """Search the swapkit documentation."""
            return "\n\n".join(h.chunk.text for h in self.rag.retrieve(query, k=3))

        self.agent = AgentSpec(
            "helper",
            "You answer questions about swapkit from its documentation.",
            [search_docs, *memory_tools(self.memory)],
        )

    def ask(self, question: str) -> tuple[str, list[str]]:
        passages = [h.chunk.text for h in self.rag.retrieve(question, k=3)]
        result = self.runtime.run(question, [self.agent])
        self.memory.save(f"Asked: {question}", topic="questions")
        return result.answer, passages


def load_docs() -> list[Document]:
    paths = sorted(path for pattern in DOCS for path in ROOT.glob(pattern))
    return [Document(str(p.relative_to(ROOT)), p.read_text(), {"path": p.name}) for p in paths]


def open_config(path: Path) -> Config:
    os.chdir(path.parent)  # relative paths in settings.toml are relative to it
    return load_config(path)


def show_backends(config: Config) -> None:
    """What a Settings tab shows: each part, its current choice and the other choices."""
    for key, registry in PARTS.items():
        current = config.get(key)
        current = ", ".join(current) if isinstance(current, list) else current
        print(f"{key} = {current}")
        for info in registry.describe():
            mark = "*" if info.name in str(current).split(", ") else " "
            print(f"   {mark} {info.name:22} {info.summary}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--settings", default=str(HERE / "settings.toml"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("backends", help="list every part, its choice and the alternatives")
    setter = commands.add_parser("set", help="change one setting and save the file")
    setter.add_argument("key")
    setter.add_argument("value", help="JSON for lists and numbers, else text")
    asker = commands.add_parser("ask", help="answer a question about swapkit")
    asker.add_argument("question")
    commands.add_parser("eval", help="score the app on testset.jsonl")
    commands.add_parser("voice", help="one spoken turn with the configured voice stages")
    args = parser.parse_args(argv)

    config = open_config(Path(args.settings).resolve())
    if args.command == "backends":
        show_backends(config)
    elif args.command == "set":
        try:
            value = json.loads(args.value)
        except json.JSONDecodeError:
            value = args.value
        config.set(args.key, value)
        print(f"saved {args.key} = {value!r} to {config.save()}")
    elif args.command == "ask":
        app = DemoApp(config)
        answer, _ = app.ask(args.question)
        print(answer)
        print(
            f"\n(memory: {config.get('memory.backend')}, rag: {config.get('rag.backend')}, "
            f"llm: {config.get('llm.backend')}, runtime: {config.get('agents.runtime.backend')})"
        )
    elif args.command == "eval":
        app = DemoApp(config)
        runner = open_evals(config.section("evals"), llm=app.llm)
        result = runner.run(load_samples(HERE / "testset.jsonl"), answer=app.ask)
        out = result.write(HERE / "data" / "eval-report")
        print(result.markdown())
        print(f"report written to {out}")
    elif args.command == "voice":
        app = DemoApp(config)
        phrase = str(config.get("voice.gate.wake_phrase.phrase", ""))

        def respond(text: str) -> str:  # answer the question, not the wake phrase
            if phrase and text.lower().startswith(phrase.lower()):
                text = text[len(phrase) :].lstrip(" ,")
            return app.ask(text)[0]

        session = open_voice(config.section("voice"), respond=respond)
        turn = session.turn(tone(1.0))  # stands in for microphone audio
        print(f"heard: {turn.transcript!r}, answered: {turn.accepted}")
        if turn.accepted:
            print(f"reply: {turn.reply}\n(spoken audio: {turn.audio.seconds:.1f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
