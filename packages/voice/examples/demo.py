"""Voice assistant demo: talk to it through the microphone and it answers out loud.

Each turn: microphone -> Whisper (speech to text) -> gate (loud enough, optional wake
phrase) -> an agent with tools (time, remember, recall) -> Piper (text to speech) ->
speakers. Whisper and Piper are free, open-source models that run on your machine: no
account, no API key, and no audio leaves the computer.

    uv sync --all-packages --extra whisper --extra piper --extra mic
    uv run python packages/voice/examples/demo.py                       # talk to it
    uv run python packages/voice/examples/demo.py --wake "hey computer" # only after the phrase
    uv run python packages/voice/examples/demo.py --wav question.wav    # a recording instead

Replies come from Anthropic if ANTHROPIC_API_KEY is set, else from Ollama (free, local)
if it is running, else from a small offline responder that knows the time and the date
and remembers what you tell it. The first run downloads Whisper tiny.en (about 75 MB)
and a Piper voice (about 60 MB).
"""

import argparse
import logging
import os
import re
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

from swapkit.agents import AgentSpec, memory_tools, open_runtime, tool
from swapkit.core import llms
from swapkit.memory import open_memory
from swapkit.voice import Audio, open_voice

os.environ.setdefault("HF_HUB_VERBOSITY", "error")  # no "set a HF_TOKEN" notice for public models

RATE = 16000  # Whisper wants 16 kHz mono
BLOCK = RATE // 10  # the microphone is read in 0.1 s blocks
INSTRUCTIONS = (
    "You are a friendly voice assistant. Your replies are spoken aloud, so answer in one "
    "or two short sentences of plain words: no lists, no markdown, no emoji. Use remember "
    "when the user tells you something worth keeping, recall when they ask about something "
    "they told you before, and current_time for the time or the date."
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--wav", nargs="+", type=Path, help="answer these WAV files, not the mic")
    p.add_argument("--wake", default="", help="answer only turns that start with this phrase")
    p.add_argument("--llm", choices=["auto", "anthropic", "ollama", "offline"], default="auto")
    p.add_argument("--model", help="LLM model (default: claude-haiku-5-5 or llama3.2)")
    p.add_argument("--whisper", default="tiny.en", help="tiny.en (75 MB), base.en, base, small")
    p.add_argument("--voice", default="en_US-lessac-medium", help="Piper voice name")
    p.add_argument("--min-rms", type=float, default=0.01, help="quieter turns are ignored")
    p.add_argument("--no-speak", action="store_true", help="print replies, don't play them")
    p.add_argument(
        "--data",
        type=Path,
        default=Path.home() / ".cache" / "swapkit" / "voice-demo",
        help="where the voice, the memory and the last reply are kept",
    )
    return p.parse_args()


# ------------------------------------------------------------------ the reply
def pick_llm(choice: str, model: str | None):
    """The LLM to answer with, and a label for it; (None, ...) means offline."""
    has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    if choice == "anthropic" or (choice == "auto" and has_key):
        model = model or "claude-haiku-5-5"
        return llms.create("anthropic", model=model), f"anthropic ({model})"
    if choice == "ollama" or (choice == "auto" and _ollama_running()):
        model = model or "llama3.2"
        llm = llms.create(
            "openai_compat", model=model, base_url="http://localhost:11434/v1", api_key_env=""
        )
        return llm, f"ollama ({model})"
    return None, "offline responder (set ANTHROPIC_API_KEY or start Ollama for an LLM)"


def _ollama_running() -> bool:
    try:
        urllib.request.urlopen("http://localhost:11434/api/tags", timeout=1)
        return True
    except OSError:
        return False


@tool
def current_time() -> str:
    """The current local date and time."""
    return datetime.now().strftime("%A %d %B %Y, %H:%M")


def make_responder(llm, store, wake: str):
    def strip_wake(text: str) -> str:
        if wake and text.lower().startswith(wake.lower()):
            text = text[len(wake) :]
        return text.strip(" ,.!?") or text

    if llm is None:
        return lambda text: offline_reply(strip_wake(text), store)

    runtime = open_runtime({"approval": "deny"}, llm=llm)
    assistant = AgentSpec("assistant", INSTRUCTIONS, [current_time, *memory_tools(store)])

    def respond(text: str) -> str:
        try:
            return runtime.run(strip_wake(text), [assistant]).answer or "Sorry, I lost my way."
        except Exception as error:  # a network or key problem should not end the session
            print(f"  (LLM error: {type(error).__name__}: {error})")
            return "Sorry, I could not reach the language model."

    return respond


def offline_reply(text: str, store) -> str:
    """Enough to try the voice pipeline without any LLM."""
    lower = text.lower()
    now = datetime.now()
    if match := re.search(r"\bremember (?:that )?(.+)", text, re.IGNORECASE):
        store.save(match[1].rstrip("."), topic="notes")
        return "Okay, I'll remember that."
    if re.search(r"\b(do you remember|what did i tell you|recall)\b", lower):
        query = re.sub(r".*\b(remember|tell you|recall)\b( about)?", "", lower).strip(" ?.")
        hits = store.search(query or "notes", k=2) if query else []
        if hits:
            return "You told me: " + "; ".join(hit.text for hit in hits) + "."
        notes = store.read("notes").splitlines() if "notes" in store.topics() else []
        return ("You told me: " + "; ".join(notes[-2:]) + ".") if notes else "Nothing yet."
    if "time" in lower:
        return f"It's {now.strftime('%I:%M %p').lstrip('0')}."
    if re.search(r"\b(date|day)\b", lower):
        return f"Today is {now.strftime('%A, %B')} {now.day}."
    if re.search(r"\b(hello|hi|hey)\b", lower):
        return "Hello! Ask me the time, or tell me something to remember."
    return f"You said: {text}. I can tell the time and remember things."


# ------------------------------------------------------------- audio in, out
def sounddevice():
    try:
        import numpy as np
        import sounddevice as sd
    except ImportError:
        sys.exit("The microphone needs the mic extra: uv sync --all-packages --extra mic ...")
    return sd, np


def level(np, samples) -> float:
    return float(np.sqrt(np.mean((samples.astype(np.float32) / 32768) ** 2)))


def ambient_level() -> float:
    """How loud the room is when nobody speaks, from half a second of listening."""
    sd, np = sounddevice()
    return level(np, sd.rec(RATE // 2, samplerate=RATE, channels=1, dtype="int16", blocking=True))


def record(threshold: float, max_seconds: float = 15, end_silence: float = 1.0):
    """Record until a second of silence after speech. Returns (audio, heard speech)."""
    sd, np = sounddevice()
    blocks, heard, quiet = [], False, 0
    with sd.InputStream(samplerate=RATE, channels=1, dtype="int16", blocksize=BLOCK) as stream:
        while len(blocks) < max_seconds * 10:
            data, _ = stream.read(BLOCK)
            blocks.append(data.copy())
            if level(np, data) >= threshold:
                heard, quiet = True, 0
            elif heard:
                quiet += 1
                if quiet >= end_silence * 10:
                    break
            elif len(blocks) >= 50:  # five seconds and nobody spoke
                break
    return Audio(np.concatenate(blocks).tobytes(), RATE), heard


def play(audio: Audio) -> None:
    sd, np = sounddevice()
    sd.play(np.frombuffer(audio.pcm, dtype=np.int16), audio.sample_rate)
    sd.wait()


def load_wav(path: Path) -> Audio:
    audio = Audio.from_wav(path)
    if audio.sample_rate == RATE:
        return audio
    import numpy as np  # resample to 16 kHz for Whisper

    samples = np.frombuffer(audio.pcm, dtype=np.int16).astype(np.float32)
    positions = np.arange(0, len(samples), audio.sample_rate / RATE)
    return Audio(np.interp(positions, np.arange(len(samples)), samples).astype(np.int16).tobytes())


# ---------------------------------------------------------------------- main
def piper_voice(name: str, folder: Path) -> Path:
    from piper_tts.download_voices import download_voice

    path = folder / f"{name}.onnx"
    if not path.exists():
        print(f"downloading the Piper voice {name} ...")
        folder.mkdir(parents=True, exist_ok=True)
        download_voice(name, folder)
    return path


def main() -> None:
    args = parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    llm, llm_label = pick_llm(args.llm, args.model)
    store = open_memory({"backend": "files", "files": {"directory": str(args.data / "memory")}})

    gate = {"backends": ["loudness"], "loudness": {"min_rms": args.min_rms}}
    if args.wake:
        gate["backends"].append("wake_phrase")
        gate["wake_phrase"] = {"phrase": args.wake}
    config = {
        "stt": {"backend": "faster_whisper", "faster_whisper": {"model": args.whisper}},
        "tts": {"backend": "piper", "piper": {"voice": str(piper_voice(args.voice, args.data))}},
        "gate": gate,
    }
    print(f"loading Whisper {args.whisper} ...")
    import ctranslate2  # Whisper's engine; hide its start-up tips

    ctranslate2.set_log_level(logging.ERROR)
    session = open_voice(config, respond=make_responder(llm, store, args.wake))

    timings: dict[str, float] = {}

    def timed(name, fn):
        def run(*a):
            start = time.perf_counter()
            try:
                return fn(*a)
            finally:
                timings[name] = time.perf_counter() - start

        return run

    session.stt.transcribe = timed("hear", session.stt.transcribe)
    session.respond = timed("think", session.respond)
    session.tts.synthesize = timed("speak", session.tts.synthesize)

    print(f"speech to text : Whisper {args.whisper}")
    print(f"text to speech : Piper {args.voice}")
    print(
        f"gate           : {' + '.join(gate['backends'])}"
        + (f" ('{args.wake}')" if args.wake else "")
        + f", min_rms {args.min_rms}"
    )
    print(f"replies        : {llm_label}")
    print(f"data           : {args.data}")

    def turn(audio: Audio) -> None:
        timings.clear()
        result = session.turn(audio)
        print(f"  you    : {result.transcript or '(nothing understood)'}")
        if not result.accepted:
            if result.transcript and audio.rms() < args.min_rms:
                reason = f"quieter than --min-rms {args.min_rms} (it was {audio.rms():.3f})"
            elif result.transcript and args.wake:
                reason = f"it did not start with '{args.wake}'"
            else:
                reason = "no speech"
            print(f"  (not answered: {reason})")
            return
        print(f"  reply  : {result.reply}")
        print("  timing : " + ", ".join(f"{k} {v:.2f}s" for k, v in timings.items()))
        if result.audio is not None:
            (args.data / "last-reply.wav").write_bytes(result.audio.to_wav())
            if not args.no_speak:
                play(result.audio)

    if args.wav:
        for path in args.wav:
            print(f"\n[{path.name}]")
            turn(load_wav(path))
        return

    ambient = ambient_level()
    threshold = max(args.min_rms, ambient * 3)
    print(f"room level     : {ambient:.3f} (speech starts above {threshold:.3f})")
    print("\nPress Enter, speak, then pause. Ctrl+C quits.")
    try:
        while True:
            input("\n[Enter to talk] ")
            print("  listening ...")
            audio, heard = record(threshold)
            if not heard:
                print("  (heard nothing)")
                continue
            turn(audio)
    except KeyboardInterrupt, EOFError:
        print("\nbye")


if __name__ == "__main__":
    main()
