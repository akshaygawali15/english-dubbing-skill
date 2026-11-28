# Zero-Gap AI Dubbing Skill (DaVinci Resolve Studio 21 + OmniVoice LoRA)

An agent skill and reusable Python toolkit for producing time-locked, tonally matched English voice-over dubs synced directly to cut dialogue tracks (`A1`) inside **DaVinci Resolve Studio 21**.

## Features
- **Exact Edit-Point Alignment + Short Clip Merging:** Aligns verbatim captions to real spoken `A1` clip boundaries (ignoring Resolve `Cross Fade` items) and merges short half-sentence fragments with adjacent clips so every subtitle cue and dub slot forms a complete sentence.
- **Cross-Lingual Pronunciation Precision:** Preserves regional proper nouns in native Devanagari with possessive rewriting (`of / by <Name>`) and spoken numeral normalization so OmniVoice speaks naturally without stuttering or syllable dragging.
- **Duration-Locked Zero-Gap Synthesis:** Targets `slot - 0.20 s` directly during generation (handling `<= 2`-word clips via `speed` fallback) to eliminate dead-air gaps (~`97%` active fill).
- **Whisper Quality & Repetition Audit:** Automatically checks all generated clips for reference bleed, low RMS, dropped words, intra-clip stutters, and cross-clip repeated phrases.
- **Spectral EQ Matching & Resolve Mastering:** Zero-phase 80 Hz HPF + consensus PSD curve matching across all clips, followed by Resolve `AI Voice Isolation`, `AI Dialogue Leveler`, and `ITU-R BS.1770-4` (`-16 LKFS`, `-2.0 dBTP`) loudness leveling.

## Repository Layout
- `SKILL.md` — Agent skill instructions for automated end-to-end execution.
- `scripts/align_a1_subtitles.py` — Bounce alignment + half-sentence clip merging into `.srt`, numbered text, and `merged_clips.json`.
- `scripts/normalize_tts_text.py` — Devanagari proper-noun, possessive, and numeral normalization into TTS JSON.
- `scripts/synth_and_eq_match.py` — Duration-locked OmniVoice synthesis, Whisper + repetition audit, zero-gap `atempo` sync, and spectral EQ matching.
- `scripts/resolve_dub_helpers.py` — DaVinci Resolve 21 helper functions for clip export, batch track append, and Voice Isolation / Dialogue Leveler / Normalize FX.

## Quick Usage
```bash
# 1. Align captions to A1 bounce and merge half-sentence fragments
python scripts/align_a1_subtitles.py \
  --clips a1_clips.json \
  --wav a1_master.mov \
  --srt captions.srt \
  --out-srt merged_cuts.srt \
  --out-lines source_lines.txt \
  --out-clips merged_clips.json

# 2. Translate source_lines.txt -> english_lines.txt, then normalize for TTS
python scripts/normalize_tts_text.py \
  --clips merged_clips.json \
  --lines english_lines.txt \
  --out-json tts_lines.json

# 3. Generate duration-locked audio, audit quality/repetitions, sync, and EQ-match
python scripts/synth_and_eq_match.py \
  --tts-json tts_lines.json \
  --model /path/to/omnivoice_lora_model \
  --out-root ./dub_output
```

## Requirements
- Python 3.10+
- `ffmpeg` on system `PATH`
- DaVinci Resolve Studio 21 (for scripting helpers)
- Python packages listed in `requirements.txt` + OmniVoice runtime
