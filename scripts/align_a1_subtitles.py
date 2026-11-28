"""Align SRT dialogue lines onto Resolve A1 cuts and merge half-sentence fragments.

1. Slices bounced A1 audio by real clip windows (from a1_clips.json).
2. Transcribes each slice with cached openai/whisper-base (retrying decoder
   repetitions cleanly with language="hi", no_repeat_ngram_size=3).
3. Runs monotonic Viterbi DP over phonetic skeletons to split clean SRT words
   accurately at A1 edit points.
4. Merges very short / half-sentence clips with adjacent clips (when gap <= max_gap_s)
   so every subtitle cue and dub line forms a complete thought/sentence.
"""

from __future__ import annotations

import argparse
import difflib
import json
import pathlib
import re
import subprocess
import unicodedata

import numpy as np
import torch
from transformers import pipeline


DEVA_MAP = {
    "क": "k", "ख": "k", "ग": "g", "घ": "g", "ङ": "n",
    "च": "c", "छ": "c", "ज": "j", "झ": "j", "ञ": "n",
    "ट": "t", "ठ": "t", "ड": "d", "ढ": "d", "ण": "n",
    "त": "t", "थ": "t", "द": "d", "ध": "d", "न": "n",
    "प": "p", "फ": "f", "ब": "b", "भ": "b", "म": "m",
    "य": "y", "र": "r", "ल": "l", "ळ": "l", "व": "v",
    "श": "s", "ष": "s", "स": "s", "ह": "h",
    "क़": "k", "ख़": "k", "ग़": "g", "ज़": "j", "ड़": "d", "ढ़": "d", "फ़": "f",
    "ऋ": "r", "अ": "a", "आ": "a", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u",
    "ए": "e", "ऐ": "e", "ओ": "o", "औ": "o",
    "ा": "", "ि": "", "ी": "", "ु": "", "ू": "", "ृ": "r", "े": "", "ै": "", "ो": "", "ौ": "",
    "ं": "n", "ः": "", "ँ": "n", "्": "", "़": "", "ॉ": "", "ॅ": "",
}
URDU_MAP = {
    "ا": "", "آ": "", "ب": "b", "پ": "p", "ت": "t", "ٹ": "t", "ث": "s", "ج": "j", "چ": "c",
    "ح": "h", "خ": "k", "د": "d", "ڈ": "d", "ذ": "j", "ر": "r", "ڑ": "r", "ز": "j", "ژ": "j",
    "س": "s", "ش": "s", "ص": "s", "ض": "s", "ط": "t", "ظ": "j", "ع": "", "غ": "g", "ف": "f",
    "ق": "k", "ک": "k", "گ": "g", "ل": "l", "م": "m", "ن": "n", "ں": "n", "و": "v", "ہ": "h",
    "ھ": "h", "ی": "y", "ے": "", "ئ": "y", "ۂ": "h",
}


def skel(s: str) -> str:
    """Convert Devanagari/Urdu/Latin word to a consonant phonetic skeleton."""
    s = unicodedata.normalize("NFKD", s.lower())
    out = []
    for ch in s:
        if unicodedata.combining(ch):
            continue
        if ch in DEVA_MAP:
            out.append(DEVA_MAP[ch])
        elif ch in URDU_MAP:
            out.append(URDU_MAP[ch])
        elif "a" <= ch <= "z" or "0" <= ch <= "9":
            out.append(ch)
    res = "".join(out)
    for src, dst in (("ph", "f"), ("bh", "b"), ("dh", "d"), ("th", "t"), ("kh", "k"), ("gh", "g"), ("sh", "s"), ("ch", "c"), ("w", "v"), ("z", "j"), ("q", "k")):
        res = res.replace(src, dst)
    res = re.sub(r"[aeiouh]+", "", res)
    return re.sub(r"(.)\1+", r"\1", res)


def parse_srt_ts(ts: str) -> float:
    h, m, s_ms = ts.split(":")
    s, ms = s_ms.split(",")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def fmt_srt_ts(sec: float) -> str:
    ms_tot = int(round(sec * 1000))
    ms = ms_tot % 1000
    s_tot = ms_tot // 1000
    return f"{s_tot // 3600:02d}:{(s_tot // 60) % 60:02d}:{s_tot % 60:02d},{ms:03d}"


def edge_score(asr_text: str, win_words: list[dict], at_start: bool = True) -> float:
    aw = [skel(x) for x in re.findall(r"\S+", asr_text) if skel(x)]
    ww = [x["sk"] for x in win_words if x["sk"]]
    if not aw or not ww:
        return 0.0
    a1 = aw[0] if at_start else aw[-1]
    w1 = ww[0] if at_start else ww[-1]
    r1 = difflib.SequenceMatcher(None, a1[:5], w1[:5]).ratio() if a1 and w1 else 0.0
    a_seg = "".join(aw[:4] if at_start else aw[-4:])
    w_seg = "".join(ww[:4] if at_start else ww[-4:])
    L = min(len(a_seg), len(w_seg), 14)
    r4 = difflib.SequenceMatcher(None, a_seg[:L] if at_start else a_seg[-L:], w_seg[:L] if at_start else w_seg[-L:]).ratio() if L > 0 else 0.0
    return 0.45 * r1 + 0.55 * r4


def ends_sentence(text: str) -> bool:
    t = text.strip()
    return bool(t) and t[-1] in ".?!।"


def merge_half_sentence_clips(
    raw_cues: list[dict],
    max_gap_s: float = 0.15,
    min_dur_s: float = 2.5,
    max_merged_dur_s: float = 14.0,
) -> list[dict]:
    """Merge short / half-sentence clips with neighbors to form full-sentence cues."""
    if not raw_cues:
        return []

    merged = [dict(raw_cues[0])]
    for nxt in raw_cues[1:]:
        cur = merged[-1]
        gap = nxt["start_s"] - cur["end_s"]
        comb_dur = nxt["end_s"] - cur["start_s"]
        cur_words = len(cur["text"].split())
        nxt_words = len(nxt["text"].split())

        cur_incomplete = (not ends_sentence(cur["text"])) and (cur["dur_s"] < min_dur_s or cur_words < 6)
        nxt_tiny_tail = (not ends_sentence(cur["text"])) and (nxt["dur_s"] < 1.8 or nxt_words <= 3)

        if gap <= max_gap_s and comb_dur <= max_merged_dur_s and (cur_incomplete or nxt_tiny_tail or not cur["text"]):
            cur["end_f"] = nxt["end_f"]
            cur["end_s"] = nxt["end_s"]
            cur["dur_s"] = round(cur["end_s"] - cur["start_s"], 4)
            cur["text"] = f"{cur['text']} {nxt['text']}".strip()
        else:
            merged.append(dict(nxt))

    for idx, item in enumerate(merged, 1):
        item["idx"] = idx
    return merged


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clips", required=True, help="Path to a1_clips.json exported from Resolve")
    ap.add_argument("--wav", required=True, help="Bounced A1 audio (.wav or .mov)")
    ap.add_argument("--srt", required=True, help="Source clean SRT file")
    ap.add_argument("--out-srt", required=True, help="Output cut/merged SRT file")
    ap.add_argument("--out-lines", required=True, help="Output numbered 1-line-per-cue text file")
    ap.add_argument("--out-clips", default=None, help="Optional JSON of final (merged) clip windows")
    ap.add_argument("--no-merge", action="store_true", help="Keep raw 1-to-1 clip cuts without merging short fragments")
    ap.add_argument("--min-dur", type=float, default=2.5, help="Threshold below which incomplete clauses merge forward")
    ap.add_argument("--max-merged-dur", type=float, default=14.0, help="Max merged subtitle duration in seconds")
    args = ap.parse_args()

    clip_payload = json.loads(pathlib.Path(args.clips).read_text(encoding="utf-8"))
    clips = [c for c in clip_payload["clips"] if "Cross Fade" not in c.get("name", "")]

    proc = subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", args.wav, "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"],
        capture_output=True,
        check=True,
    )
    mono16 = np.frombuffer(proc.stdout, dtype=np.float32)
    pipe = pipeline("automatic-speech-recognition", model="openai/whisper-base", device=0, dtype=torch.float16)

    asr_clips = []
    for c in clips:
        seg = mono16[max(0, int(round(c["start_s"] * 16000))) : min(len(mono16), int(round(c["end_s"] * 16000)))]
        rms = float(np.sqrt(np.mean(seg * seg))) if len(seg) > 0 else 0.0
        if rms < 0.002 or len(seg) < 1600:
            txt = ""
        else:
            kw = {"language": "mr", "task": "transcribe"}
            rkw = {"return_timestamps": True, "chunk_length_s": 28} if len(seg) > 29 * 16000 else {}
            txt = pipe({"array": seg, "sampling_rate": 16000}, generate_kwargs=kw, **rkw)["text"].strip()
            ws = txt.split()
            if (c["end_s"] - c["start_s"]) > 1.2 and (len(ws) < 3 or len(set(ws)) <= max(2, len(ws) * 0.25)):
                hkw = {"language": "hi", "task": "transcribe", "no_repeat_ngram_size": 3}
                h_rkw = {"return_timestamps": True} if len(seg) > 29 * 16000 else {}
                txt = pipe({"array": seg, "sampling_rate": 16000}, generate_kwargs=hkw, **h_rkw)["text"].strip()
        asr_clips.append(
            {
                "start_f": c["start_f"],
                "end_f": c["end_f"],
                "start_s": c["start_s"],
                "end_s": c["end_s"],
                "dur_s": round(c["end_s"] - c["start_s"], 4),
                "rms": rms,
                "asr": txt,
            }
        )

    txt_srt = pathlib.Path(args.srt).read_text(encoding="utf-8-sig")
    words = []
    for b in re.split(r"\r?\n\r?\n", txt_srt.strip()):
        ls = b.splitlines()
        if len(ls) >= 3 and "-->" in ls[1]:
            t0, t1 = [parse_srt_ts(x.strip()) for x in ls[1].split("-->")]
            ws = " ".join(ls[2:]).split()
            n = max(1, len(ws))
            for k, w in enumerate(ws):
                wt = t0 + (t1 - t0) * ((k + 0.5) / n)
                words.append({"w": w, "t": wt, "sk": skel(w)})

    N, M = len(words), len(asr_clips)
    cands = [[0]]
    for k in range(1, M):
        t_cut = 0.5 * (asr_clips[k - 1]["end_s"] + asr_clips[k]["start_s"])
        near = [j for j in range(1, N) if abs(words[j]["t"] - t_cut) <= 8.0]
        if not near:
            bj = min(range(1, N), key=lambda j: abs(words[j]["t"] - t_cut))
            near = list(range(max(1, bj - 10), min(N, bj + 11)))
        cands.append(near)

    dp, back = [{0: 0.0}], [{}]
    for k in range(1, M):
        t_cut = 0.5 * (asr_clips[k - 1]["end_s"] + asr_clips[k]["start_s"])
        cur_dp, cur_bk = {}, {}
        prev_items = sorted(dp[k - 1].items())
        for j in cands[k]:
            s_l = edge_score(asr_clips[k - 1]["asr"], words[max(0, j - 4) : j], at_start=False)
            s_r = edge_score(asr_clips[k]["asr"], words[j : min(N, j + 4)], at_start=True)
            t_pen = 0.06 * abs(words[j]["t"] - t_cut)
            p_bon = 0.25 if (j > 0 and words[j - 1]["w"][-1] in ".?!।") else 0.0
            best_v, best_p = -1e9, -1
            for pj, pv in prev_items:
                if pj > j:
                    continue
                seg_l = j - pj
                dur = asr_clips[k - 1]["dur_s"]
                l_pen = 5.0 if (asr_clips[k - 1]["rms"] >= 0.002 and seg_l == 0) else (1.5 if seg_l > max(3, dur * 5.2 + 6) else 0.0)
                val = pv + 3.0 * (s_l + s_r) + p_bon - t_pen - l_pen
                if val > best_v:
                    best_v, best_p = val, pj
            if best_p >= 0:
                cur_dp[j], cur_bk[j] = best_v, best_p
        dp.append(cur_dp)
        back.append(cur_bk)

    best_last = max(dp[M - 1].items(), key=lambda kv: kv[1])[0]
    splits = [N]
    cur = best_last
    for k in range(M - 1, 0, -1):
        splits.append(cur)
        cur = back[k][cur]
    splits.append(0)
    splits.reverse()

    raw_cues = []
    for i, c in enumerate(asr_clips):
        seg_txt = " ".join(w["w"] for w in words[splits[i] : splits[i + 1]]).strip()
        raw_cues.append(
            {
                "idx": i + 1,
                "start_f": c["start_f"],
                "end_f": c["end_f"],
                "start_s": c["start_s"],
                "end_s": c["end_s"],
                "dur_s": c["dur_s"],
                "text": seg_txt,
            }
        )

    final_cues = raw_cues if args.no_merge else merge_half_sentence_clips(raw_cues, min_dur_s=args.min_dur, max_merged_dur_s=args.max_merged_dur)

    srt_blocks, line_rows = [], []
    for c in final_cues:
        srt_blocks.append(f"{c['idx']}\n{fmt_srt_ts(c['start_s'])} --> {fmt_srt_ts(c['end_s'])}\n{c['text']}")
        line_rows.append(f"{c['idx']}. {c['text']}")

    pathlib.Path(args.out_srt).write_text("\n\n".join(srt_blocks) + "\n", encoding="utf-8")
    pathlib.Path(args.out_lines).write_text("\n".join(line_rows) + "\n", encoding="utf-8")
    if args.out_clips:
        pathlib.Path(args.out_clips).write_text(
            json.dumps({"fps": clip_payload.get("fps", 60.0), "count": len(final_cues), "clips": final_cues}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    print(f"Aligned {M} raw A1 cuts -> {len(final_cues)} cues ({args.out_srt})")


if __name__ == "__main__":
    main()
