# voice

One voice turn behind small interfaces: speech to text, a gate that decides whether to
answer, your reply function, then text to speech. Each stage is picked in config:

| stage | choices | decides |
|---|---|---|
| speech to text | `faster_whisper`, `scripted` | what was said |
| gate | `allow_all`, `loudness`, `wake_phrase`, `speaker_id` (combinable) | whether to answer it |
| text to speech | `piper`, `silence` | how the reply sounds |

`faster_whisper` and `piper` are free, open-source models that run on your own machine:
no account, no API key, and no audio leaves the computer. `scripted` and `silence` are
offline stand-ins for tests.

## Installation

See [Installation](../../README.md#installation) in the main README. The real models
are optional extras:

| extra | installs | for |
|---|---|---|
| `whisper` | faster-whisper | the `faster_whisper` speech-to-text |
| `piper` | piper-tts | the `piper` text-to-speech |
| `speaker` | resemblyzer | the `speaker_id` gate |
| `mic` | sounddevice | microphone and speakers, used by the demo |

```sh
# inside a clone of swapkit: everything the demo needs
uv sync --all-packages --extra whisper --extra piper --extra mic

# or in your own project
uv add "swapkit-voice[whisper,piper] @ git+https://github.com/msmidhunms/swapkit#subdirectory=packages/voice"
```

`uv sync` installs exactly what you ask for, so a later plain `uv sync --all-packages`
removes these extras again; repeat the `--extra` flags when you sync.

The models download on first use: Whisper from Hugging Face into
`~/.cache/huggingface`, and a Piper voice from wherever you put it (the demo does this
for you).

| model | size | notes |
|---|---|---|
| Whisper `tiny.en` | about 75 MB | English only, fastest; good for short commands |
| Whisper `base.en` / `base` | about 145 MB | more accurate; `base` handles other languages |
| Whisper `small` | about 480 MB | noticeably more accurate, slower |
| Piper `en_US-lessac-medium` | about 60 MB | a clear US English voice; [other voices](https://huggingface.co/rhasspy/piper-voices) |

On an Apple Silicon laptop, `tiny.en` transcribes a short question in about 0.3 s and
Piper speaks a sentence in about 0.1 s, both on the CPU.

## Demo: a voice assistant

[`examples/demo.py`](examples/demo.py) is a working voice assistant: press Enter, speak,
pause, and it answers out loud.

```sh
uv sync --all-packages --extra whisper --extra piper --extra mic
uv run python packages/voice/examples/demo.py
```

Each turn runs: microphone, Whisper, a gate (loud enough, and an optional wake phrase),
an agent with three tools (`current_time`, `remember`, `recall`), Piper, speakers. It
prints what it heard, the reply, and how long each stage took.

**Where replies come from.** The demo picks the first one available:

1. **Anthropic**, if `ANTHROPIC_API_KEY` is set (paid).
2. **Ollama**, if it is running on this machine. Free and local:
   install it from [ollama.com](https://ollama.com), then `ollama pull llama3.2`
   (about 2 GB). For a smaller download, `ollama pull qwen2.5:1.5b` (about 1 GB) and add
   `--model qwen2.5:1.5b`.
3. **An offline responder**, otherwise. No model at all: it knows the time and the
   date, remembers what you tell it ("remember that ..."), and recalls it ("what did I
   tell you about ..."). Enough to try the whole voice pipeline with nothing else
   installed.

With an LLM, the agent decides when to use its tools, so you can talk freely.

**Things to try:**

- "What time is it?"
- "Remember that my sister's birthday is on the ninth of March." Then, even after a
  restart: "What did I tell you about my sister?"
- Start it with `--wake "hey computer"` and it answers only turns that begin with that
  phrase.

**Options:**

| option | default | meaning |
|---|---|---|
| `--wake PHRASE` | none | answer only turns that start with this phrase |
| `--whisper MODEL` | `tiny.en` | `base.en` or `base` if it mishears you |
| `--voice NAME` | `en_US-lessac-medium` | any [Piper voice](https://huggingface.co/rhasspy/piper-voices) name; downloaded on first use |
| `--llm` | `auto` | `anthropic`, `ollama` or `offline` to force one |
| `--model NAME` | `claude-haiku-5-5` / `llama3.2` | the LLM model |
| `--min-rms LEVEL` | `0.01` | turns quieter than this are ignored |
| `--wav FILE ...` | | answer recordings instead of the microphone |
| `--no-speak` | | print replies without playing them |
| `--data FOLDER` | `~/.cache/swapkit/voice-demo` | the Piper voice, the memory, and `last-reply.wav` |

**Notes:**

- The first time, macOS asks whether your terminal may use the microphone. If the demo
  only ever says "(heard nothing)", allow it in System Settings, Privacy & Security,
  Microphone, then restart the terminal.
- It measures the room for half a second at start-up, so stay quiet until
  "Press Enter" appears. Recording stops after a second of silence.
- Choose a wake phrase of ordinary words. Small Whisper models may split made-up words
  ("swapkit" becomes "swap kit"), and then the phrase never matches.
- Memory is kept in `--data` with the `memory` package, so what it remembers survives
  restarts. Delete the folder to start over.

Output on macOS (Apple Silicon), with three recorded questions passed as `--wav` files
and no LLM, so the offline responder answers:

```text
speech to text : Whisper tiny.en
text to speech : Piper en_US-lessac-medium
gate           : loudness, min_rms 0.01
replies        : offline responder (set ANTHROPIC_API_KEY or start Ollama for an LLM)
data           : <temp folder>

[q4.wav]
  you    : What time is it?
  reply  : It's 6:58 PM.
  timing : hear 0.24s, think 0.00s, speak 0.44s

[q2.wav]
  you    : Remember that my sister's birthday is on 9 March.
  reply  : Okay, I'll remember that.
  timing : hear 0.26s, think 0.00s, speak 0.05s

[q3.wav]
  you    : Hey computer, what did I tell you about my sister?
  reply  : You told me: my sister's birthday is on 9 March.
  timing : hear 0.32s, think 0.00s, speak 0.13s
```

Speech to text takes about a quarter of a second per sentence, and Piper speaks a reply
in well under half a second, all on the CPU.

## Quick start

```python
from swapkit.voice import Audio, open_voice

session = open_voice(
    {
        "stt": {"backend": "faster_whisper", "faster_whisper": {"model": "tiny.en"}},
        "tts": {"backend": "piper", "piper": {"voice": "voices/en_US-lessac-medium.onnx"}},
        "gate": {"backend": "loudness"},
    },
    respond=lambda text: f"You said: {text}",
)

turn = session.turn(Audio.from_wav("question.wav"))     # 16 kHz mono for Whisper
print(turn.transcript, turn.accepted, turn.reply)
if turn.audio:
    open("reply.wav", "wb").write(turn.audio.to_wav())
```

`respond` is any function from text to text, such as an agent from the `agents`
package wrapped in a lambda, so `voice` does not depend on `agents`.

## How a turn works

`session.turn(audio)` returns a `Turn(transcript, accepted, reply, audio)`:

1. Speech to text turns the audio into a transcript.
2. If the transcript is empty, or the gate refuses, the turn stops with
   `accepted=False` and no reply.
3. Otherwise `respond(transcript)` gives the reply, and text to speech turns it into
   `audio`.

The gate runs after transcription, so `wake_phrase` can read the words. That also means
a turn the gate refuses has still been transcribed.

## Audio

`Audio(pcm, sample_rate)` holds 16-bit mono samples.

```python
audio = Audio.from_wav("in.wav")       # 16-bit WAV; a stereo file keeps the left channel
audio.seconds, audio.rms()             # length, and loudness from 0 to 1
open("out.wav", "wb").write(audio.to_wav())
```

`faster_whisper` needs 16 kHz audio and raises an error for any other rate; the demo
shows one way to resample. Piper voices produce audio at their own rate (22,050 Hz for
`medium` voices).

## Gates

| gate | answers when | options |
|---|---|---|
| `allow_all` | always | |
| `loudness` | the audio is at least this loud | `min_rms` (default `0.02`) |
| `wake_phrase` | the transcript starts with the phrase; case and punctuation are ignored | `phrase` (default `"hey assistant"`) |
| `speaker_id` | the voice matches the owner's, from enrollment recordings | `enrollment` (WAV paths), `threshold` (default `0.75`) |

Several gates combine so that all must accept: `backends = ["loudness", "wake_phrase"]`.
They run in the order listed, so put cheap ones first.

`speaker_id` compares each turn's voice with the average of a few recordings of the
owner. Record three or four sentences in your normal voice for `enrollment`. Raise
`threshold` if it answers other people; lower it if it ignores you.

## Using it from config

```toml
# settings.toml
[voice.stt]
backend = "faster_whisper"             # faster_whisper | scripted

[voice.stt.faster_whisper]
model = "tiny.en"                      # tiny.en, base.en, base, small, ...
device = "cpu"
compute_type = "int8"
language = "en"

[voice.tts]
backend = "piper"                      # piper | silence

[voice.tts.piper]
voice = "voices/en_US-lessac-medium.onnx"

[voice.gate]
backends = ["loudness", "wake_phrase"] # or backend = "allow_all"

[voice.gate.loudness]
min_rms = 0.01

[voice.gate.wake_phrase]
phrase = "hey computer"
```

```python
from swapkit.core import load_config
from swapkit.voice import open_voice

config = load_config("settings.toml")
session = open_voice(config.section("voice"), respond=my_agent)
```

With no section, `open_voice` uses `scripted`, `silence` and `allow_all`, which need
nothing installed.

## Adding your own backend

Register a speech-to-text, text-to-speech or gate backend in your app:

```python
from swapkit.voice import Audio, tts

@tts.register("macos_say")
class SayTTS:
    def synthesize(self, text: str) -> Audio:
        ...   # return the spoken text as Audio
```

Or, from a separate package, declare entry points in the `swapkit.voice.stt`,
`swapkit.voice.tts` or `swapkit.voice.gate` groups. A speech-to-text backend needs
`transcribe(audio) -> str`, a text-to-speech one `synthesize(text) -> Audio`, and a gate
`accept(audio, transcript) -> bool`.

## Tests

```sh
uv run pytest packages/voice
```

The tests use the offline backends only; Whisper, Piper and `speaker_id` are not run
in CI.
