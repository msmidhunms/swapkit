"""The voice interfaces. Audio is 16-bit mono PCM with a sample rate.

    SpeechToText.transcribe(audio) -> str
    TextToSpeech.synthesize(text) -> Audio
    SpeakerGate.accept(audio, transcript) -> bool      should the assistant answer this?

`VoiceSession` (session.py) chains them into one turn. Streaming and full-duplex
transports (LiveKit, WebRTC) are a session-level concern and can be added as
another session backend later without changing these three interfaces.
"""

from __future__ import annotations

import array
import io
import math
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from swapkit.core import Registry


@dataclass(frozen=True)
class Audio:
    pcm: bytes  # 16-bit signed little-endian mono
    sample_rate: int = 16000

    @property
    def seconds(self) -> float:
        return len(self.pcm) / 2 / self.sample_rate

    @classmethod
    def from_wav(cls, source: str | Path | bytes) -> Audio:
        handle = io.BytesIO(source) if isinstance(source, bytes) else open(source, "rb")
        with handle, wave.open(handle) as w:
            if w.getsampwidth() != 2:
                raise ValueError("only 16-bit WAV is supported")
            frames = w.readframes(w.getnframes())
            if w.getnchannels() == 2:  # keep the left channel
                samples = array.array("h", frames)
                frames = array.array("h", samples[0::2]).tobytes()
            elif w.getnchannels() != 1:
                raise ValueError("only mono or stereo WAV is supported")
            return cls(frames, w.getframerate())

    def to_wav(self) -> bytes:
        out = io.BytesIO()
        with wave.open(out, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self.sample_rate)
            w.writeframes(self.pcm)
        return out.getvalue()

    def rms(self) -> float:
        """Loudness from 0 to 1."""
        samples = array.array("h", self.pcm)
        if not samples:
            return 0.0
        return math.sqrt(sum(s * s for s in samples) / len(samples)) / 32768

    def to_float32(self):
        """Samples as a numpy float32 array in -1..1 (needs numpy)."""
        import numpy as np

        return np.frombuffer(self.pcm, dtype=np.int16).astype(np.float32) / 32768


@runtime_checkable
class SpeechToText(Protocol):
    def transcribe(self, audio: Audio) -> str: ...


@runtime_checkable
class TextToSpeech(Protocol):
    def synthesize(self, text: str) -> Audio: ...


@runtime_checkable
class SpeakerGate(Protocol):
    def accept(self, audio: Audio, transcript: str) -> bool:
        """True if the assistant should answer: the owner is speaking, to it."""
        ...


stt: Registry[SpeechToText] = Registry("speech-to-text", "swapkit.voice.stt", SpeechToText)
tts: Registry[TextToSpeech] = Registry("text-to-speech", "swapkit.voice.tts", TextToSpeech)
gates: Registry[SpeakerGate] = Registry("voice gate", "swapkit.voice.gate", SpeakerGate)


def tone(seconds: float, frequency: float = 440.0, volume: float = 0.3, rate: int = 16000) -> Audio:
    """A sine tone, for tests and examples."""
    n = int(seconds * rate)
    peak = int(volume * 32767)
    samples = array.array(
        "h", (int(peak * math.sin(2 * math.pi * frequency * i / rate)) for i in range(n))
    )
    return Audio(samples.tobytes(), rate)
