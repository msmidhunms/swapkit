"""voice: speech in, reply out, every stage picked in config.

from swapkit.voice import Audio, open_voice

session = open_voice(config.section("voice"), respond=lambda text: agent(text))
turn = session.turn(Audio.from_wav("hello.wav"))
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from swapkit.voice.base import (
    Audio,
    SpeakerGate,
    SpeechToText,
    TextToSpeech,
    gates,
    stt,
    tone,
    tts,
)
from swapkit.voice.gating import AllOf
from swapkit.voice.session import Turn, VoiceSession


def open_gate(section: dict[str, Any] | str | None) -> SpeakerGate:
    """One gate (`backend = "wake_phrase"`) or several that must all accept
    (`backends = ["loudness", "speaker_id"]`), each with its own options table."""
    if not section:
        return gates.from_config("allow_all")
    if isinstance(section, dict) and section.get("backends"):
        return AllOf([gates.from_config({**section, "backend": n}) for n in section["backends"]])
    return gates.from_config(section)


def open_voice(section: dict[str, Any] | None, respond: Callable[[str], str]) -> VoiceSession:
    """The session a config section picks.

    [voice.stt]
    backend = "faster_whisper"        # scripted | faster_whisper
    [voice.stt.faster_whisper]
    model = "tiny"
    [voice.tts]
    backend = "piper"                 # silence | piper
    [voice.gate]
    backends = ["loudness", "wake_phrase"]   # or backend = "allow_all"
    """
    section = section or {}
    return VoiceSession(
        stt=stt.from_config(section.get("stt") or "scripted"),
        tts=tts.from_config(section.get("tts") or "silence"),
        gate=open_gate(section.get("gate")),
        respond=respond,
    )


__all__ = [
    "Audio",
    "SpeakerGate",
    "SpeechToText",
    "TextToSpeech",
    "Turn",
    "VoiceSession",
    "gates",
    "open_gate",
    "open_voice",
    "stt",
    "tone",
    "tts",
]
__version__ = "0.4.0"
