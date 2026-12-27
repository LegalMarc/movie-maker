"""Film sections with absolute times, in the shape the music cue sheet expects."""

from __future__ import annotations

from typing import Dict, List

from src.core.models import NarrativeStoryboard
from src.director import layout as L

LOWER_THIRD_DELAY_SEC = 0.6


def film_sections(sb: NarrativeStoryboard, policy: L.LayoutPolicy = L.DEFAULT_POLICY) -> List[Dict]:
    """[{id, kind, start_sec, duration_sec, montage, narration, breathing, map, card_sec}] in absolute seconds."""
    st = L.segment_starts(sb, policy)
    secs: List[Dict] = []

    def montage_span(clips):
        a = st[f"clip:{clips[0].clip_id}"]
        last = clips[-1]
        return [round(a, 3), round(st[f"clip:{last.clip_id}"] + last.duration_sec, 3)]

    if sb.cold_open:
        a, b = montage_span(sb.cold_open)
        secs.append({"id": "cold_open", "kind": "cold_open", "start_sec": 0.0, "duration_sec": b, "montage": [[a, b]],
                     "narration": [], "breathing": [], "map": [], "card_sec": None})
    if sb.opening_card:
        t0 = st["title"]
        secs.append({"id": "title", "kind": "title", "start_sec": round(t0, 3), "duration_sec": sb.opening_card_sec,
                     "montage": [], "narration": [], "breathing": [], "map": [], "card_sec": round(t0, 3)})
    br = {c: (a, b) for c, a, b in L.breathing_windows(sb, policy)}
    for (cid, a, b), chap in zip(L.chapter_spans(sb, policy), sb.chapters):
        m = st[f"map:{cid}"]
        first = chap.clips[0]
        bidx = next(i for i, c in enumerate(chap.clips) if c.is_breathing)
        mont = [round(st[f"clip:{first.clip_id}"], 3), round(st[f"clip:{chap.clips[bidx].clip_id}"], 3)]
        narr = []
        if chap.voiceover:
            narr = [[round(chap.voiceover.timeline_start_sec, 3), round(chap.voiceover.timeline_start_sec + chap.voiceover.duration_sec, 3)]]
        secs.append({"id": cid, "kind": "chapter", "start_sec": round(a, 3), "duration_sec": round(b - a, 3),
                     "montage": [mont], "narration": narr, "breathing": [[round(br[cid][0], 3), round(br[cid][1], 3)]],
                     "map": [[round(m, 3), round(m + chap.map_scene.duration_sec, 3)]],
                     "card_sec": round(st[f"clip:{first.clip_id}"] + LOWER_THIRD_DELAY_SEC, 3)})
    if sb.reprise:
        a, b = montage_span(sb.reprise)
        secs.append({"id": "reprise", "kind": "reprise", "start_sec": a, "duration_sec": round(b - a, 3), "montage": [[a, b]],
                     "narration": [], "breathing": [], "map": [], "card_sec": None})
    if sb.end_card:
        t0 = st["end"]
        secs.append({"id": "end", "kind": "end", "start_sec": round(t0, 3), "duration_sec": sb.end_card_sec,
                     "montage": [], "narration": [], "breathing": [], "map": [], "card_sec": round(t0, 3)})
    # contiguous sections: transitions overlap pictures, but the music plan must tile the film exactly
    for cur, nxt in zip(secs, secs[1:]):
        cur["duration_sec"] = round(nxt["start_sec"] - cur["start_sec"], 3)
        end = cur["start_sec"] + cur["duration_sec"]
        for key in ("montage", "narration", "breathing", "map"):
            cur[key] = [[a, min(b, round(end, 3))] for a, b in cur[key] if a < end]
    secs[-1]["duration_sec"] = round(L.layout(sb, policy)[3] - secs[-1]["start_sec"], 3)
    return secs
