"""One voice turn: hear, decide whether to answer, reply, speak.

    session = VoiceSession(stt, tts, gate, respond=my_agent)
    turn = session.turn(Audio.from_wav("question.wav"))
    turn.transcript, turn.accepted, turn.reply, turn.audio

`respond` is any function from text to text, such as an agent runtime wrapped in
a lambda, so voice never depends on the agents package.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from swapkit.voice.base import Audio, SpeakerGate, SpeechToText, TextToSpeech


@dataclass(frozen=True)
class Turn:
    transcript: str
    accepted: bool
    reply: str = ""
    audio: Audio | None = None


class VoiceSession:
    def __init__(
        self,
        stt: SpeechToText,
        tts: TextToSpeech,
        gate: SpeakerGate,
        respond: Callable[[str], str],
    ):
        self.stt, self.tts, self.gate, self.respond = stt, tts, gate, respond

    def turn(self, audio: Audio) -> Turn:
        transcript = self.stt.transcribe(audio).strip()
        if not transcript or not self.gate.accept(audio, transcript):
            return Turn(transcript, accepted=False)
        reply = self.respond(transcript)
        return Turn(transcript, True, reply, self.tts.synthesize(reply) if reply else None)
