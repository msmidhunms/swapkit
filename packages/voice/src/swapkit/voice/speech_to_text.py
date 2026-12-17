"""Speech-to-text backends.

scripted        returns given transcripts in order; offline tests and demos
faster_whisper  Whisper on CPU or GPU via faster-whisper (swapkit-voice[whisper]);
                "tiny" or "base" run in real time on a laptop CPU
"""

from __future__ import annotations

from collections.abc import Iterable

from swapkit.voice.base import Audio


class ScriptedSTT:
    """Returns the given transcripts in order, then repeats the last one."""

    def __init__(self, transcripts: Iterable[str] = ("",)):
        self.transcripts = list(transcripts) or [""]
        self.calls = 0

    def transcribe(self, audio: Audio) -> str:
        text = self.transcripts[min(self.calls, len(self.transcripts) - 1)]
        self.calls += 1
        return text


class FasterWhisperSTT:
    """Whisper via faster-whisper (needs swapkit-voice[whisper]). Not exercised in CI."""

    def __init__(
        self,
        model: str = "tiny",
        device: str = "cpu",
        compute_type: str = "int8",
        language: str | None = "en",
    ):
        from faster_whisper import WhisperModel

        self.model = WhisperModel(model, device=device, compute_type=compute_type)
        self.language = language

    def transcribe(self, audio: Audio) -> str:
        if audio.sample_rate != 16000:
            raise ValueError("faster_whisper expects 16 kHz audio; resample first")
        segments, _ = self.model.transcribe(audio.to_float32(), language=self.language)
        return " ".join(s.text.strip() for s in segments).strip()
