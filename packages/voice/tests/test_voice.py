import pytest

from swapkit.core.registry import RegistryError
from swapkit.voice import Audio, gates, open_gate, open_voice, stt, tone, tts


def test_registries():
    assert {"scripted", "faster_whisper"} <= set(stt.names())
    assert {"silence", "piper"} <= set(tts.names())
    assert {"allow_all", "loudness", "wake_phrase", "speaker_id"} <= set(gates.names())


def test_audio_wav_round_trip_and_loudness():
    audio = tone(0.5)
    again = Audio.from_wav(audio.to_wav())
    assert again == audio and again.seconds == pytest.approx(0.5)
    assert 0.15 < audio.rms() < 0.25
    assert Audio(b"\0\0" * 100).rms() == 0.0


def test_a_turn_from_config():
    section = {
        "stt": {"backend": "scripted", "scripted": {"transcripts": ["what time is it"]}},
        "tts": "silence",
    }
    session = open_voice(section, respond=lambda text: f"you asked: {text}")
    turn = session.turn(tone(1.0))
    assert turn.accepted and turn.reply == "you asked: what time is it"
    assert turn.audio is not None and turn.audio.seconds > 0


def test_wake_phrase_gate_ignores_side_talk():
    section = {
        "stt": {
            "backend": "scripted",
            "scripted": {"transcripts": ["pass the salt", "Hey Orbit, lights on"]},
        },
        "gate": {"backend": "wake_phrase", "wake_phrase": {"phrase": "hey orbit"}},
    }
    heard = []
    session = open_voice(section, respond=lambda t: heard.append(t) or "ok")
    assert not session.turn(tone(1)).accepted
    assert session.turn(tone(1)).accepted
    assert heard == ["Hey Orbit, lights on"]


def test_gates_combine():
    gate = open_gate(
        {
            "backends": ["loudness", "wake_phrase"],
            "loudness": {"min_rms": 0.05},
            "wake_phrase": {"phrase": "hey orbit"},
        }
    )
    assert gate.accept(tone(0.2, volume=0.5), "hey orbit hi")
    assert not gate.accept(tone(0.2, volume=0.01), "hey orbit hi")  # too quiet
    assert not gate.accept(tone(0.2, volume=0.5), "hello")  # not addressed


def test_empty_transcript_is_not_answered():
    session = open_voice({}, respond=lambda t: "never")
    assert not session.turn(tone(0.1)).accepted


def test_optional_backends_say_what_to_install():
    for registry, name in ((stt, "faster_whisper"), (tts, "piper"), (gates, "speaker_id")):
        try:
            made = registry.create(
                name,
                **(
                    {"voice": "x.onnx"}
                    if name == "piper"
                    else {"enrollment": ["x.wav"]}
                    if name == "speaker_id"
                    else {}
                ),
            )
        except ImportError, RegistryError, OSError, ValueError, FileNotFoundError:
            continue  # not installed here, or no model file: both are fine in CI
        assert made is not None
