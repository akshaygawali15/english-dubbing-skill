"""Reusable helper snippets for extracting A1 cuts and applying Resolve audio FX.

Run inside DaVinci Resolve scripting environment (or pass sections to run_script_unsafe
in <= 5-second batches to stay well under MCP bridge timeouts).
"""

from __future__ import annotations

import json
import os
import wave


def export_a1_clips(resolve, out_json: str) -> dict:
    """Export real spoken A1 clips (filtering Cross Fade transitions) to JSON."""
    tl = resolve.GetProjectManager().GetCurrentProject().GetCurrentTimeline()
    fps = float(tl.GetSetting("timelineFrameRate"))
    a1 = tl.GetItemListInTrack("audio", 1)
    real = []
    for it in a1:
        name = it.GetName()
        if "Cross Fade" in name:
            continue
        sf, ef = int(it.GetStart()), int(it.GetEnd())
        real.append(
            {
                "idx": len(real) + 1,
                "name": name,
                "start_f": sf,
                "end_f": ef,
                "start_s": round(sf / fps, 4),
                "end_s": round(ef / fps, 4),
                "dur_s": round((ef - sf) / fps, 4),
            }
        )
    payload = {"timeline": tl.GetName(), "fps": fps, "count": len(real), "clips": real}
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def append_synced_clips_batch(
    resolve,
    sync_dir: str,
    clips: list[dict],
    track_index: int,
    bin_name: str,
    batch_size: int = 35,
) -> int:
    """Append a slice of pre-synced WAV clips cleanly into target audio track."""
    proj = resolve.GetProjectManager().GetCurrentProject()
    tl = proj.GetCurrentTimeline()
    mp = proj.GetMediaPool()
    root = mp.GetRootFolder()

    tbin = next((s for s in root.GetSubFolderList() if s.GetName() == bin_name), None)
    if tbin is None:
        tbin = mp.AddSubFolder(root, bin_name)
    by_name = {c.GetName(): c for c in tbin.GetClipList()}

    infos = []
    for item in clips:
        fname = f"{item['idx']:03d}.wav"
        mpi = by_name[fname]
        cfps = float(mpi.GetClipProperty("FPS") or "30.0")
        fp = mpi.GetClipProperty("Frames")
        tc_frames = int(fp) if fp and str(fp).isdigit() else 10**9
        with wave.open(os.path.join(sync_dir, fname), "rb") as wf:
            actual_dur = wf.getnframes() / float(wf.getframerate())
        end_frame = min(tc_frames, int(actual_dur * cfps + 0.25))
        infos.append(
            {
                "mediaPoolItem": mpi,
                "startFrame": 0,
                "endFrame": end_frame,
                "mediaType": 2,
                "trackIndex": track_index,
                "recordFrame": int(item["start_f"]),
            }
        )

    for b0 in range(0, len(infos), batch_size):
        chunk = infos[b0 : b0 + batch_size]
        res = mp.AppendToTimeline(chunk)
        if not res or len(res) != len(chunk):
            raise RuntimeError(f"AppendToTimeline batch {b0} failed")
    return len(tl.GetItemListInTrack("audio", track_index))


def apply_voice_fx_slice(resolve, items: list, vi_amount: int = 45) -> tuple[int, int]:
    """Enable Voice Isolation + Dialogue Leveler on a slice of TimelineItems."""
    lvl_props = {
        "AudioDialogueLevelerEnabled": True,
        "AudioDialogueLevelerMode": resolve.DIALOGUE_LEVELER_MODE_OPTIMIZE_MODERATE_LEVELS,
        "AudioDialogueLevelerReduceLoudDialogue": True,
        "AudioDialogueLevelerLiftSoftDialogue": True,
        "AudioDialogueLevelerBackgroundReduction": True,
        "AudioDialogueLevelerOutputGain": 0.0,
    }
    vi_state = {"isEnabled": True, "amount": vi_amount}
    ok_vi = sum(1 for it in items if it.SetVoiceIsolationState(vi_state))
    ok_dl = sum(1 for it in items if it.SetProperties(lvl_props))
    return ok_vi, ok_dl


def normalize_itu_slice(resolve, tl, items: list) -> bool:
    """Normalize a <=95-clip slice independently to -16 LKFS / -2.0 dBTP."""
    return bool(
        tl.NormalizeAudioLevel(
            items,
            {
                "normalizationMode": "ITU-R BS.1770-4",
                "targetLevel": -2.0,
                "targetLoudness": -16.0,
                "setLevelMode": resolve.NORMALIZE_AUDIO_SET_LEVEL_INDEPENDENT,
            },
        )
    )
