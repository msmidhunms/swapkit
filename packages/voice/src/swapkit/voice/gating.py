"""Gates: should the assistant answer what it just heard?

allow_all    answer everything
loudness     ignore audio quieter than a threshold (room noise, distant talk)
wake_phrase  answer only when the transcript starts with a phrase ("hey orbit")
speaker_id   answer only the enrolled owner's voice (swapkit-voice[speaker])

Gates combine: `all_of` accepts only if every gate does, so "owner's voice and
loud enough" is two lines of config.
"""

from __future__ import annotations

import re

from swapkit.voice.base import Audio, SpeakerGate


class AllowAll:
    """Answer everything."""

    def accept(self, audio: Audio, transcript: str) -> bool:
        return True


class LoudnessGate:
    """Ignore audio quieter than min_rms (0..1), such as room noise or distant talk."""

    def __init__(self, min_rms: float = 0.02):
        self.min_rms = min_rms

    def accept(self, audio: Audio, transcript: str) -> bool:
        return audio.rms() >= self.min_rms


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


class WakePhraseGate:
    """Answer only when the transcript starts with the wake phrase."""

    def __init__(self, phrase: str = "hey assistant"):
        self.phrase = _words(phrase)

    def accept(self, audio: Audio, transcript: str) -> bool:
        return bool(self.phrase) and _words(transcript)[: len(self.phrase)] == self.phrase


class SpeakerIdGate:
    """Answer only the enrolled owner's voice (needs swapkit-voice[speaker]). Not run in CI.

    `enrollment` lists WAV files of the owner speaking; their mean voice embedding is
    compared with each turn's by cosine similarity.
    """

    def __init__(self, enrollment: list[str], threshold: float = 0.75):
        import numpy as np
        from resemblyzer import VoiceEncoder, preprocess_wav

        if not enrollment:
            raise ValueError("speaker_id needs at least one enrollment WAV of the owner")
        self._np, self._preprocess = np, preprocess_wav
        self.encoder = VoiceEncoder()
        self.threshold = threshold
        embeddings = [self._embed(Audio.from_wav(path)) for path in enrollment]
        mean = np.mean(embeddings, axis=0)
        self.owner = mean / np.linalg.norm(mean)

    def _embed(self, audio: Audio):
        wav = self._preprocess(audio.to_float32(), source_sr=audio.sample_rate)
        return self.encoder.embed_utterance(wav)

    def accept(self, audio: Audio, transcript: str) -> bool:
        embedding = self._embed(audio)
        similarity = float(self._np.dot(embedding, self.owner) / self._np.linalg.norm(embedding))
        return similarity >= self.threshold


class AllOf:
    """Accept only if every gate accepts (cheap gates first)."""

    def __init__(self, gates: list[SpeakerGate]):
        self.gates = gates

    def accept(self, audio: Audio, transcript: str) -> bool:
        return all(g.accept(audio, transcript) for g in self.gates)
