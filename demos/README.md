# Demo Audio Files

These audio files were generated using the Qwen3 TTS Rust inference engine with the `Qwen3-TTS-12Hz-0.6B-CustomVoice` model.

## Vivian (English)

```bash
./target/release/tts \
  models/Qwen3-TTS-12Hz-0.6B-CustomVoice \
  "The morning sun cast golden light across the quiet valley, where birds sang melodies that echoed through the mist." \
  Vivian \
  english
mv output.wav demos/vivian_english.wav
```

## Ryan (English)

```bash
./target/release/tts \
  models/Qwen3-TTS-12Hz-0.6B-CustomVoice \
  "Technology continues to reshape how we live and work, bringing both new opportunities and unexpected challenges to communities around the world." \
  Ryan \
  english
mv output.wav demos/ryan_english.wav
```

