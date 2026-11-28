"""Zero-gap duration-locked OmniVoice synthesis, Whisper ASR & repetition audit,
edge-only trimming, atempo slot fitting, and zero-phase spectral EQ matching.

Example:
    python synth_and_eq_match.py \
        --tts-json tts_lines.json \
        --model ./akshay_v2_model \
        --out-root ./dub_output
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import subprocess
import time
import wave

import numpy as np
import scipy.signal
import torch
from omnivoice.models.omnivoice import OmniVoice
from omnivoice.utils.dtype import tts_dtype_name
from transformers import pipeline


BLEED_TOKENS = (
    "dhakka",
    "raahili",
    "olakh",
    "julale",
    "inspiring",
    "story is",
    "kingdom",
    "लंडनमध्ये पोहोच",
    "धक्कादायक",
    "जुळलेलीच",
    "राहिलेली",
)


def compute_gen_targets(items: list[dict]) -> list[dict]:
    """Attach gen_dur / fallback speed so short fragments never choke OmniVoice."""
    out = []
    for it in items:
        d1 = float(it["dur_s"])
        words = len(it["tts"].split())
        entry = dict(it)
        if words <= 2 or d1 < 1.15:
            entry["use_speed"] = 1.25 if d1 < 1.1 else 1.05
            entry["gen_dur"] = None
        else:
            est_10 = max(0.55, words * 0.42)
            want = max(0.45, d1 - 0.20)
            gen_dur = min(want, est_10 / 0.72)
            gen_dur = max(gen_dur, est_10 / 1.32)
            entry["gen_dur"] = round(min(d1 - 0.06, gen_dur), 3)
            entry["use_speed"] = None
        out.append(entry)
    return out


def _norm_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def detect_repetitions(asr_records: list[dict], items: list[dict]) -> dict:
    """Detect accidental word/phrase repetitions within a clip and across clip boundaries."""
    intra_clip_repeats = []
    cross_clip_repeats = []

    for rec in asr_records:
        idx = rec["idx"]
        ws = _norm_words(rec["asr"])
        hits = []
        # 1. Immediate unigram stutter ("the the", excluding rare valid English like "had had")
        for i in range(len(ws) - 1):
            if ws[i] == ws[i + 1] and len(ws[i]) >= 2 and ws[i] not in {"had"}:
                hits.append(f"unigram:{ws[i]}")
        # 2. Repeated bigram or trigram inside the same clip
        for n in (2, 3):
            for i in range(len(ws) - 2 * n + 1):
                if ws[i : i + n] == ws[i + n : i + 2 * n]:
                    hits.append(f"{n}-gram:{' '.join(ws[i:i+n])}")
        if hits:
            intra_clip_repeats.append({"idx": idx, "hits": sorted(set(hits)), "asr": rec["asr"]})

    # 3. Cross-clip boundary duplicate check across consecutive clips (script + ASR)
    for i in range(len(items) - 1):
        w_cur = _norm_words(items[i]["tts"])
        w_nxt = _norm_words(items[i + 1]["tts"])
        a_cur = _norm_words(asr_records[i]["asr"])
        a_nxt = _norm_words(asr_records[i + 1]["asr"])

        overlap_script = []
        for n in (4, 3, 2):
            if len(w_cur) >= n and len(w_nxt) >= n and w_cur[-n:] == w_nxt[:n]:
                overlap_script.append(" ".join(w_cur[-n:]))
                break
        overlap_asr = []
        for n in (4, 3, 2):
            if len(a_cur) >= n and len(a_nxt) >= n and a_cur[-n:] == a_nxt[:n]:
                overlap_asr.append(" ".join(a_cur[-n:]))
                break
        if overlap_script or overlap_asr:
            cross_clip_repeats.append(
                {
                    "left_idx": items[i]["idx"],
                    "right_idx": items[i + 1]["idx"],
                    "script_overlap": overlap_script,
                    "asr_overlap": overlap_asr,
                }
            )

    return {"intra_clip_repeats": intra_clip_repeats, "cross_clip_repeats": cross_clip_repeats}


def trim_edges_and_norm(arr: np.ndarray, sr: int) -> np.ndarray:
    """Trim leading/trailing silence only (preserving internal breaths) and normalize."""
    hop = max(1, int(0.010 * sr))
    nf = len(arr) // hop
    if nf < 5:
        return arr
    rms = np.sqrt(np.mean(arr[: nf * hop].reshape(nf, hop) ** 2, axis=1))
    thr = max(0.006, float(np.max(rms)) * 0.03)
    act = np.where(rms > thr)[0]
    if len(act) == 0:
        return arr
    s0 = max(0, act[0] * hop - int(0.015 * sr))
    e0 = min(len(arr), (act[-1] + 1) * hop + int(0.025 * sr))
    out = arr[s0:e0].copy()
    cur_rms = float(np.sqrt(np.mean(out * out)))
    if cur_rms > 1e-5:
        out *= min(0.125 / cur_rms, 0.89 / max(float(np.max(np.abs(out))), 1e-5))
    fade = min(int(0.004 * sr), len(out) // 4)
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        out[:fade] *= ramp
        out[-fade:] *= ramp[::-1]
    return out


def atempo_chain(ratio: float) -> str:
    """Chain ffmpeg atempo filters safely inside [0.55, 1.9] per stage."""
    parts = []
    r = ratio
    while r > 1.9:
        parts.append("atempo=1.9")
        r /= 1.9
    while r < 0.55:
        parts.append("atempo=0.55")
        r /= 0.55
    parts.append(f"atempo={r:.5f}")
    return ",".join(parts)


def spectral_eq_match_dir(sync_dir: pathlib.Path, count: int) -> None:
    """Zero-phase 80Hz HPF + consensus spectral curve matching keeping sample lengths exact."""
    sr = 48000
    win = 2048
    hop = 480
    freqs = np.fft.rfftfreq(win, 1 / sr)

    def active_psd(x: np.ndarray) -> np.ndarray:
        if len(x) < win:
            frm = np.pad(x, (0, win - len(x)))[None, :] * np.hanning(win)
        else:
            nf = max(1, (len(x) - win) // hop)
            frm = np.stack([x[k * hop : k * hop + win] * np.hanning(win) for k in range(nf)])
        mag = np.abs(np.fft.rfft(frm, axis=1)) ** 2
        en = np.mean(mag, axis=1)
        keep = en > max(1e-9, float(np.max(en)) * 0.04)
        psd = np.mean(mag[keep], axis=0) if np.any(keep) else np.mean(mag, axis=0)
        return np.maximum(psd, 1e-12)

    def smooth_log(arr: np.ndarray, k: int = 13) -> np.ndarray:
        ker = np.hanning(k)
        ker /= ker.sum()
        return np.convolve(np.pad(arr, k // 2, mode="edge"), ker, mode="valid")

    wavs, psds, long_psds = [], [], []
    band_m = (freqs >= 120) & (freqs <= 8000)
    for i in range(1, count + 1):
        p = sync_dir / f"{i:03d}.wav"
        with wave.open(str(p), "rb") as wf:
            x = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        psd = active_psd(x)
        psd_norm = psd / (np.mean(psd[band_m]) + 1e-12)
        wavs.append((p, x))
        psds.append(psd_norm)
        if len(x) >= 2.0 * sr:
            long_psds.append(psd_norm)

    target_psd = np.median(np.stack(long_psds or psds), axis=0)
    target_db = smooth_log(10.0 * np.log10(target_psd + 1e-12))
    sos_hp = scipy.signal.butter(2, 80.0, btype="highpass", fs=sr, output="sos")

    taper = np.ones_like(freqs)
    taper[freqs < 90] = np.clip(freqs[freqs < 90] / 90.0, 0.0, 1.0)
    hi_m = freqs > 11000
    taper[hi_m] = np.clip(1.0 - (freqs[hi_m] - 11000) / 4000.0, 0.0, 1.0)

    for (p, x), psd_norm in zip(wavs, psds):
        orig_len = len(x)
        x_hp = scipy.signal.sosfiltfilt(sos_hp, x).astype(np.float32)
        clip_db = smooth_log(10.0 * np.log10(psd_norm + 1e-12))
        diff_db = np.clip((target_db - clip_db) * 0.85, -6.5, 6.5) * taper
        gain_freq = (10.0 ** (diff_db / 20.0)).astype(np.float32)
        ir = np.fft.fftshift(np.fft.irfft(gain_freq, n=win)) * np.hanning(win)
        y = scipy.signal.fftconvolve(x_hp, ir, mode="same").astype(np.float32)

        nf = max(1, len(y) // 480)
        frm_e = np.sqrt(np.mean(y[: nf * 480].reshape(nf, 480) ** 2, axis=1))
        sp = frm_e > max(0.008, float(np.max(frm_e)) * 0.06)
        sp_rms = float(np.sqrt(np.mean(frm_e[sp] ** 2))) if np.any(sp) else float(np.sqrt(np.mean(y * y)))
        if sp_rms > 1e-5:
            y *= min(0.1258 / sp_rms, 0.89 / max(float(np.max(np.abs(y))), 1e-5))
        y = np.clip(y[:orig_len], -0.89, 0.89)
        pcm = np.clip(y * 32767.0, -32768, 32767).astype(np.int16)
        with wave.open(str(p), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tts-json", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--model", default=os.environ.get("OMNIVOICE_MODEL_DIR", "./akshay_v2_model"))
    ap.add_argument("--ref-wav", default=None, help="Optional reference WAV (defaults to <model>/ref_bilingual_v2.wav)")
    ap.add_argument("--ref-txt", default=None, help="Optional reference transcript (defaults to <model>/ref_bilingual_v2.txt)")
    ap.add_argument("--fps", type=float, default=60.0)
    args = ap.parse_args()

    out_root = pathlib.Path(args.out_root)
    raw_dir = out_root / "raw"
    clean_dir = out_root / "clean"
    sync_dir = out_root / "synced"
    for d in (raw_dir, clean_dir, sync_dir):
        d.mkdir(parents=True, exist_ok=True)

    items = compute_gen_targets(json.loads(pathlib.Path(args.tts_json).read_text(encoding="utf-8")))
    model_dir = pathlib.Path(args.model)
    ref_wav = args.ref_wav or str(model_dir / "ref_bilingual_v2.wav")
    ref_txt = args.ref_txt or (model_dir / "ref_bilingual_v2.txt").read_text(encoding="utf-8")

    model = OmniVoice.from_pretrained(str(model_dir), device_map="cuda", dtype=getattr(torch, tts_dtype_name("cuda")))
    sr = model.sampling_rate
    prompt = model.create_voice_clone_prompt(ref_audio=ref_wav, ref_text=ref_txt, preprocess_prompt=True)

    t0 = time.time()
    for it in items:
        idx = it["idx"]
        kw = {"duration": it["gen_dur"]} if it["gen_dur"] is not None else {"speed": it["use_speed"]}
        ten = model.generate(
            text=it["tts"],
            num_step=48,
            guidance_scale=2.0,
            denoise=True,
            voice_clone_prompt=prompt,
            language="English",
            seed=7100 + idx,
            **kw,
        )[0]
        arr = ten.squeeze().cpu().numpy()
        with wave.open(str(raw_dir / f"{idx:03d}.wav"), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(np.clip(arr * 32767.0, -32768, 32767).astype(np.int16).tobytes())
        if idx % 30 == 0 or idx == len(items):
            print(f"[GEN {idx:03d}/{len(items)}] wall={(time.time()-t0)/60:.2f}m", flush=True)

    del model
    torch.cuda.empty_cache()

    pipe = pipeline("automatic-speech-recognition", model="openai/whisper-base", device=0, dtype=torch.float16)
    flagged = []
    asr_records = []
    for it in items:
        idx = it["idx"]
        with wave.open(str(raw_dir / f"{idx:03d}.wav"), "rb") as wf:
            x = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(x * x)))
        x16 = scipy.signal.resample_poly(x, 2, 3).astype(np.float32)
        rkw = {"return_timestamps": True} if len(x16) > 29 * 16000 else {}
        asr = pipe({"array": x16, "sampling_rate": 16000}, generate_kwargs={"language": "en"}, **rkw)["text"].strip()
        asr_records.append({"idx": idx, "asr": asr})

        ew, aw = len(it["tts"].split()), len(asr.split())
        low = asr.lower()
        reasons = []
        if rms < 0.012:
            reasons.append(f"LOW_RMS({rms:.4f})")
        if any("\u0900" <= c <= "\u097F" for c in asr):
            reasons.append("DEVA_OUT")
        for bw in BLEED_TOKENS:
            if bw in low and bw not in it["tts"].lower():
                reasons.append(f"BLEED({bw})")
        if ew >= 6 and aw < ew * 0.62:
            reasons.append(f"FEW_W({aw}/{ew})")
        if reasons:
            flagged.append({"idx": idx, "reasons": reasons, "tts": it["tts"], "asr": asr})

    repeats = detect_repetitions(asr_records, items)
    report = {
        "quality_flagged": flagged,
        "intra_clip_repeats": repeats["intra_clip_repeats"],
        "cross_clip_repeats": repeats["cross_clip_repeats"],
    }
    (out_root / "audit_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"Audit summary -> quality_flagged={len(flagged)} | "
        f"intra_repeats={len(repeats['intra_clip_repeats'])} | "
        f"cross_repeats={len(repeats['cross_clip_repeats'])}"
    )

    for it in items:
        idx = it["idx"]
        with wave.open(str(raw_dir / f"{idx:03d}.wav"), "rb") as wf:
            sr_r = wf.getframerate()
            x = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        arr48 = scipy.signal.resample_poly(trim_edges_and_norm(x, sr_r), 2, 1)
        cp = clean_dir / f"{idx:03d}.wav"
        with wave.open(str(cp), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(48000)
            wf.writeframes(np.clip(arr48 * 32767.0, -32768, 32767).astype(np.int16).tobytes())

        cdur = len(arr48) / 48000.0
        avail_max = (it["end_f"] - it["start_f"] - 2) / args.fps
        target_ideal = max(0.35, avail_max - 0.05)
        sp = sync_dir / f"{idx:03d}.wav"
        if cdur > avail_max:
            subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(cp), "-filter:a", atempo_chain(cdur / target_ideal), "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le", str(sp)], check=True)
        elif cdur < avail_max - 0.14:
            at = max(0.84, cdur / target_ideal)
            if at < 0.99:
                subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(cp), "-filter:a", atempo_chain(at), "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le", str(sp)], check=True)
            else:
                shutil.copy2(cp, sp)
        else:
            shutil.copy2(cp, sp)

        with wave.open(str(sp), "rb") as wf:
            sdur = wf.getnframes() / 48000.0
        if sdur > avail_max:
            msamp = int(avail_max * 48000)
            with wave.open(str(sp), "rb") as wf:
                rb = wf.readframes(msamp)
            with wave.open(str(sp), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(48000)
                wf.writeframes(rb)

    spectral_eq_match_dir(sync_dir, len(items))
    print("DONE synthesis, repetition audit, sync, and spectral EQ matching ->", sync_dir)


if __name__ == "__main__":
    main()
