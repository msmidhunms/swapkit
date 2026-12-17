"""Text-to-speech backends.

silence  silent audio about as long as the text would take to say; offline tests
piper    Piper neural voices, offline on CPU (swapkit-voice[piper], plus a .onnx voice)
"""

from __future__ import annotations

import io
import wave

from swapkit.voice.base import Audio


class SilenceTTS:
    """Silent audio about as long as speaking the text would take. For tests."""

    def __init__(self, words_per_minute: int = 160, sample_rate: int = 16000):
        self.words_per_minute, self.sample_rate = words_per_minute, sample_rate

    def synthesize(self, text: str) -> Audio:
        seconds = max(len(text.split()), 1) * 60 / self.words_per_minute
        return Audio(b"\0\0" * int(seconds * self.sample_rate), self.sample_rate)


class PiperTTS:
    """Piper voices (needs swapkit-voice[piper] and a voice .onnx file). Not exercised in CI."""

    def __init__(self, voice: str):
        try:  # newer piper-tts renamed the module; `piper` stops working in 2.0
            from piper_tts import PiperVoice
        except ImportError:  # pragma: no cover - older piper-tts
            from piper import PiperVoice

        self.voice = PiperVoice.load(voice)

    def synthesize(self, text: str) -> Audio:
        out = io.BytesIO()
        with wave.open(out, "wb") as w:
            # piper-tts 1.3 renamed synthesize(text, wav) to synthesize_wav(text, wav)
            if hasattr(self.voice, "synthesize_wav"):
                self.voice.synthesize_wav(text, w)
            else:  # pragma: no cover - older piper-tts
                self.voice.synthesize(text, w)
        return Audio.from_wav(out.getvalue())
