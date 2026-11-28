"""Convert English script lines + a1_clips.json into OmniVoice-ready TTS JSON.

Applies verified Marathi Devanagari proper-noun mappings, possessive rewrites
(preventing orphaned 's attachment), and spoken number normalization.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re


DEFAULT_NUM_MAP = {
    "1659": "sixteen fifty-nine",
    "1818": "eighteen eighteen",
    "1820": "eighteen twenty",
    "1875": "eighteen seventy-five",
    "1876": "eighteen seventy-six",
    "1918": "nineteen eighteen",
    "1920s-30s": "nineteen twenties and thirties",
    "1920s-thirties": "nineteen twenties and thirties",
    "1920s": "nineteen twenties",
    "1920": "nineteen twenty",
    "1927": "nineteen twenty-seven",
    "1929": "nineteen twenty-nine",
    "1930s": "nineteen thirties",
    "1930": "nineteen thirty",
    "1980": "nineteen eighty",
    "1981": "nineteen eighty-one",
    "2007": "two thousand seven",
    "2022": "twenty twenty-two",
    "2023": "twenty twenty-three",
    "2024": "twenty twenty-four",
    "350th": "three hundred fiftieth",
    "95": "ninety-five",
    "127": "one hundred twenty-seven",
    "246": "two hundred forty-six",
}

POSS_MAP = [
    ("the return of Chhatrapati Shivaji Maharaj's sword", "the return of the sword of छत्रपती शिवाजी महाराज"),
    ("Chhatrapati Shivaji Maharaj's Bhavani sword", "the भवानी sword of छत्रपती शिवाजी महाराज"),
    ("Chhatrapati Shivaji Maharaj's coronation", "the coronation of छत्रपती शिवाजी महाराज"),
    ("Chhatrapati Shivaji Maharaj's sword", "the sword of छत्रपती शिवाजी महाराज"),
    ("Shivaji Maharaj's Bhavani sword", "the भवानी sword of शिवाजी महाराज"),
    ("Shivaji Maharaj's memory", "the memory of शिवाजी महाराज"),
    ("Shivaji Maharaj's legacy", "the legacy of शिवाजी महाराज"),
    ("Shivaji Maharaj's sword", "the sword of शिवाजी महाराज"),
    ("Shivaji Maharaj's hand", "the hand of शिवाजी महाराज"),
    ("historian Indrajit Sawant's research", "research by historian इंद्रजीत सावंत"),
    ("Kolhapur's Chhatrapati Shivaji Maharaj the Fourth", "छत्रपती शिवाजी महाराज the Fourth of कोल्हापूर"),
    ("Satara's Bhavani sword", "the भवानी sword in सातारा"),
    ("Chavan's public life", "the public life of चव्हाण"),
    ("Chavan's follow-up", "the follow-up by चव्हाण"),
    ("Gadkari's poem", "the poem by गडकरी"),
    ("Antulay's official government files", "the official government files of अंतुले"),
    ("Antulay's diplomatic push", "the diplomatic push by अंतुले"),
    ("Antulay's persistent efforts", "the persistent efforts by अंतुले"),
    ("Antulay's determined effort", "the determined effort by अंतुले"),
    ("Antulay's effort", "the effort by अंतुले"),
    ("Antulay's tenure", "the tenure of अंतुले"),
    ("Antulay's push", "the push by अंतुले"),
]

DEVA_SUBS = [
    ("Chhatrapati Shivaji Maharaj", "छत्रपती शिवाजी महाराज"),
    ("Shivaji Maharaj", "शिवाजी महाराज"),
    ("Chhatrapatis", "छत्रपती rulers"),
    ("Chhatrapati", "छत्रपती"),
    ("Ram Ganesh Gadkari", "राम गणेश गडकरी"),
    ("Indrajit Sawant", "इंद्रजीत सावंत"),
    ("Yashwantrao Chavan", "यशवंतराव चव्हाण"),
    ("Sudhir Mungantiwar", "सुधीर मुनगंटीवार"),
    ("Mungantiwar", "मुनगंटीवार"),
    ("Raja Pratap Singh", "राजा प्रतापसिंह"),
    ("Afzal Khan", "अफझल खान"),
    ("Wagh Nakh", "वाघ नख"),
    ("Govindagraj", "गोविंदाग्रज"),
    ("Parasnis", "पारसनीस"),
    ("Pudumjee", "पदुमजी"),
    ("Sardesai", "सरदेसाई"),
    ("Bhavani", "भवानी"),
    ("Jagdamba", "जगदंबा"),
    ("Tulja", "तुळजा"),
    ("Karveer", "करवीर"),
    ("Kolhapur", "कोल्हापूर"),
    ("Satara", "सातारा"),
    ("Swarajya", "स्वराज्य"),
    ("Gadkari", "गडकरी"),
    ("Chavan", "चव्हाण"),
    ("Antulay", "अंतुले"),
]


def transform_tts(text: str) -> str:
    """Normalize English line with Devanagari Marathi nouns and spoken numerals."""
    t = text.replace("Shivaji Maharaj's history", "The history of शिवाजी महाराज" if ". Shivaji Maharaj's history" in text else "the history of शिवाजी महाराज")
    for src, dst in POSS_MAP:
        t = t.replace(src, dst)
    t = t.replace("to The history", "to the history")
    for src, dst in DEVA_SUBS:
        t = re.sub(r"\b" + re.escape(src) + r"\b", dst, t)
    for k in sorted(DEFAULT_NUM_MAP, key=len, reverse=True):
        t = re.sub(r"\b" + re.escape(k) + r"\b", DEFAULT_NUM_MAP[k], t)
    return t


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--lines", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    clips = [c for c in json.loads(pathlib.Path(args.clips).read_text(encoding="utf-8"))["clips"] if "Cross Fade" not in c["name"]]
    lines = [re.sub(r"^\d+\.\s*", "", x).strip() for x in pathlib.Path(args.lines).read_text(encoding="utf-8").splitlines() if x.strip()]
    if len(clips) != len(lines):
        raise ValueError(f"Line count {len(lines)} != clip count {len(clips)}")

    items = []
    for i, (c, en) in enumerate(zip(clips, lines), 1):
        tts = transform_tts(en)
        items.append({"idx": i, "start_f": c["start_f"], "end_f": c["end_f"], "dur_s": c["dur_s"], "en": en, "tts": tts})
    pathlib.Path(args.out_json).write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(items)} normalized TTS entries -> {args.out_json}")


if __name__ == "__main__":
    main()
