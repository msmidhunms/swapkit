# voice

One voice turn: speech-to-text, a gate that decides whether to answer (owner only,
wake phrase, loud enough), your reply function, then text-to-speech. Each stage is
picked in config: STT `scripted` or `faster_whisper`, TTS `silence` or `piper`, gate
`allow_all`, `loudness`, `wake_phrase` or `speaker_id`.
