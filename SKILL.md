---
name: english-dubbing
description: End-to-end zero-gap AI dubbing workflow for DaVinci Resolve Studio 21 using LoRA-adapted OmniVoice, short half-sentence clip merging onto complete sentence cues, Whisper repetition and bleed auditing, duration-locked synthesis, spectral EQ matching, and Resolve Voice Isolation + Dialogue Leveler + ITU-R BS.1770-4 loudness leveling.
---

# Zero-Gap AI Dubbing Workflow (Resolve Studio 21 + OmniVoice LoRA)

Turn a cut source dialogue track (`A1`) in DaVinci Resolve into a time-locked, full-sentence subtitle track (`ST1`) and a tonally uniform, zero-gap dubbed track (`A_N`, achieving `~97%` active slot fill with `0.06-0.16 s` inter-clip breath room and `0` overlaps).

## Prerequisites
- **DaVinci Resolve Studio 21** (Python Scripting enabled)
- **OmniVoice** runtime + checkpoint (base `k2-fsa/OmniVoice` or your fine-tuned speaker LoRA directory via `OMNIVOICE_MODEL_DIR`)
- **FFmpeg** on `PATH`
- Optional reference audio + exact transcript (`ref_bilingual.wav` + `ref_bilingual.txt`)

---

## Step 1: Extract Real `A1` Cut Boundaries
Read `audio` track `1` from the active timeline and **filter out Resolve transitions (`"Cross Fade"` in `GetName()`)** before indexing clips.
- Save `idx, start_f, end_f, start_s, end_s, dur_s` to `a1_clips.json`.
- Keep every `run_script_unsafe` call short (`<5 s`); never sleep inside Resolve scripting loops.

## Step 2: Merge Short Half-Sentence Cuts & Create Full-Sentence Subtitles (`ST1`)
Do **not** leave tiny 1-3 word / half-sentence cut clips as broken single-word subtitle cues:
1. Render `A1` alone (`ExportVideo: False, ExportAudio: True, AudioCodec: "lpcm"`, target folder without spaces; note Resolve writes `.mov` LPCM which `ffmpeg` decodes natively). Restore Deliver settings afterward.
2. Run [align_a1_subtitles.py](scripts/align_a1_subtitles.py):
   - Transcribes each raw `A1` slice with `openai/whisper-base` (`return_timestamps=True` above `29 s`; retries decoder repetitions with `language="hi", no_repeat_ngram_size=3`).
   - Aligns verbatim transcript words monotonically across cuts using phonetic skeletons.
   - **Merges short / half-sentence clips into adjacent clips** (when inter-clip gap `<= 0.15 s` and merged length `<= 14.0 s`) whenever a clip is an incomplete sentence (`dur < 2.5 s` or `< 6` words without terminal `.?!।`) or the next clip is a tiny trailing fragment (`<= 3` words / `< 1.8 s`).
   - Outputs `merged_clips.json`, `subtitles_merged.srt` (first cue starting at `00:00:00,000`), and `source_lines.txt` (1 complete sentence/thought per line).
3. In Resolve: `tl.AddTrack("subtitle")`, move playhead to `00:00:00:00`, and import via **`File > Import > Subtitle...`** (Resolve 21 API cannot import `.srt` directly to an existing track via script).

## Step 3: 1-to-1 Translation & Pronunciation Normalization
Translate `source_lines.txt` 1-to-1 into natural target lines (`~1.8 - 2.1 words/sec * dur_s` so speech fills the merged slot cleanly without rushing or leaving dead air).

Run [normalize_tts_text.py](scripts/normalize_tts_text.py) (`--clips merged_clips.json`) enforcing these OmniVoice pronunciation rules:
1. **Native Devanagari for regional proper nouns** (avoid hyphenated respellings or doubled vowels; keep words like `Tilak`, `Maharashtra`, `Kohinoor` in Latin if retroflex characters cause slurring).
2. **Never attach `'s` directly after Devanagari:** rewrite possessives using `of <Name>` / `by <Name>` before conversion so `'s` never leaks onto the next word.
3. **Expand digits, years, initials, and ordinals into spoken words:** e.g. `1875` -> `eighteen seventy-five`, `350th` -> `three hundred fiftieth`, `A. R.` spaced with periods.

## Step 4: Duration-Locked Synthesis & Repeated-Word Audit
Run [synth_and_eq_match.py](scripts/synth_and_eq_match.py):
1. **Duration locking (`num_step=48, guidance_scale=2.0, denoise=True`):**
   - Normal clips (`>= 3` words and `slot >= 1.15 s`): pass `duration = clamp(slot - 0.20, est_1.0 / 1.32, est_1.0 / 0.72)`.
   - **Short fragments (`<= 2` words or `< 1.15 s`):** never pass `duration < 0.9 s` (OmniVoice can output near-silence `~0.002 RMS`); generate with `speed=1.05..1.25` instead and let `atempo` fit cleanly.
2. **Mandatory Whisper Quality & Repeated-Word Audit (`audit_report.json`):**
   - Scans **every generated clip** for reference bleed, unexpected script tokens, low RMS (`< 0.012`), and dropped words (`aw < 0.62 * ew`).
   - **Checks for repeated words across all clips and tracks:**
     - **Intra-clip repetitions** inside Whisper ASR (accidental word stutters or duplicated 2-3 word loops like `"the the"` / `"is is"` / `"we must we must"`).
     - **Cross-clip boundary repetitions** across consecutive clips `clip[i]` tail -> `clip[i+1]` head (catching accidental timeline retakes or overlapping phrases).
   - Regenerate any flagged clip before moving to mastering.

## Step 5: Zero-Gap Sync, Spectral EQ Matching & Resolve Mastering
1. **Edge-only trim & zero-gap fit (`48 kHz mono 16-bit PCM`):**
   - Trim only leading/trailing silence (`15 ms` lead, `25 ms` tail) while preserving internal breaths.
   - Fit strictly inside `(end_f - start_f - 2) / fps` via chained `ffmpeg atempo` (`>= 0.84x` gentle relaxation floor when underfilled).
2. **Zero-phase Spectral EQ Matching:**
   - Applies `80 Hz` 2nd-order Butterworth high-pass, aligns each clip's active speech PSD toward the consensus median studio curve (`85%` blend, `±6.5 dB` clamp, tapered outside `90 Hz - 11 kHz`), and levels active RMS to `-18.0 dBFS` (`-1.0 dBTP` ceiling) with **zero duration change**.
3. **DaVinci Resolve Placement & Final Leveling ([resolve_dub_helpers.py](scripts/resolve_dub_helpers.py)):**
   - Append WAVs to a new mono audio track in `<= 35`-clip batches (prevents 10s bridge timeout).
   - Enable **`AI Voice Isolation` (`45%`)** and **`AI Dialogue Leveler`** (`OPTIMIZE_MODERATE_LEVELS`) on every clip.
   - Normalize in `<= 95`-clip batches using **`ITU-R BS.1770-4`** (`-16.0 LKFS`, `-2.0 dBTP`, `Independent`).
   - *(Note: `AI Tools > Dialogue Matcher` is UI-only in Resolve 21 API; the pre-applied spectral EQ match + Resolve Voice Isolation + Dialogue Leveler achieves uniform tone across all clips programmatically.)*

## Optional: Training a Custom Speaker LoRA
To adapt OmniVoice to a new 20–40 min voice dataset on an 8 GB GPU (`~1.91 GB` VRAM):
- Encode `24 kHz` clean utterances (`<= 650` audio tokens each) via `HiggsAudioV2TokenizerModel`.
- Wrap `q/k/v/o/gate/up/down_proj` + `audio_heads` in rank-16 LoRA (`alpha=32, dropout=0.05`) with `bfloat16` and gradient checkpointing (`use_reentrant=False`, `embeds.requires_grad_(True)`), train ~`300` steps (`grad_accum=8, lr=8e-5`), merge LoRA deltas into base linear layers, and copy `audio_tokenizer/` into the output directory.
