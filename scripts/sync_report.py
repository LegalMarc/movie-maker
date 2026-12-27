#!/usr/bin/env python3
"""Narration-picture sync report: sentence by sentence, which shots are on screen, before and after.

    .venv/bin/python scripts/sync_report.py --project projects/<name> --after after.storyboard.json \
        [--before before.storyboard.json] --out-dir /path/to/report

Writes ``sync_report.md`` (a table per chapter) and ``chapter_<id>.jpg`` contact sheets: the planned shots in order with
the narrated sentence printed above the shots that sit under it, the match confidence under each shot, and a red
border where the planner flagged the spot for the human. Nothing is rendered.
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from src.core.manifest import ProjectManifest  # noqa: E402
from src.core.models import NarrativeStoryboard  # noqa: E402
from src.curate.dedupe import analyze  # noqa: E402
from src.director import layout as L  # noqa: E402
from src.director import sentences as SE  # noqa: E402
from src.director.pipeline import prepare_assets, resolve_media_dir  # noqa: E402

TW, TH = 200, 130


def _font(size: int):
    for f in ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/Supplemental/Arial.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except Exception:
            pass
    return ImageFont.load_default()


def sentence_spans(chap, fallback_total: float) -> List:
    vo = chap.voiceover
    if vo is None:
        return []
    if vo.sentences:
        return vo.sentences
    return SE.time_sentences(vo.script_text, vo.duration_sec, vo.audio_file_path)


def on_screen(chap, a: float, b: float) -> List:
    """Clips of the chapter overlapping the absolute time span [a, b]."""
    return [c for c in chap.clips if c.timeline_start_sec < b and c.timeline_start_sec + c.duration_sec > a]


def under_sentence(sb: NarrativeStoryboard, chap, span) -> List:
    v0 = chap.voiceover.timeline_start_sec
    # a shot belongs to the sentence when it is on screen for most of the sentence's words
    return on_screen(chap, v0 + span.start_sec + 0.15, v0 + span.end_sec - 0.15)


def contact_sheet(sb, chap, spans, am: Dict, out: Path, after: bool) -> None:
    f_s, f_b = _font(13), _font(15)
    rows = []
    v0 = chap.voiceover.timeline_start_sec if chap.voiceover else 0.0
    shown = set()
    for sp in spans:
        cl = [c for c in under_sentence(sb, chap, sp) if c.clip_id not in shown]
        shown.update(c.clip_id for c in cl)
        rows.append((sp.text, cl, sp))
    rest = [c for c in chap.clips if c.clip_id not in shown]
    if rest:
        rows.append(("(after the narration)", rest, None))
    cols = 8
    W = cols * (TW + 6)
    hs = 0
    layout = []
    for text, cl, sp in rows:
        n_lines = len(textwrap.wrap(text, 150)) or 1
        h = 22 * n_lines + 6 + ((len(cl) + cols - 1) // cols) * (TH + 30) + 8
        layout.append((text, cl, sp, h))
        hs += h
    im = Image.new("RGB", (W, hs + 8), (24, 24, 26))
    d = ImageDraw.Draw(im)
    y = 4
    for text, cl, sp, h in layout:
        flag = bool(after and sp and sp.needs_review)
        d.rectangle([0, y, W, y + 22 * (len(textwrap.wrap(text, 150)) or 1) + 4], fill=(70, 30, 30) if flag else (40, 44, 60))
        for i, line in enumerate(textwrap.wrap(text, 150) or [""]):
            d.text((6, y + 2 + 22 * i), line, fill=(255, 255, 255), font=f_b)
        if sp is not None:
            conf = f"match {sp.confidence:.2f}" if after else "v5.1"
            d.text((W - 220, y + 2), f"{conf}  [{sp.timing_source}]{'  REVIEW' if flag else ''}", fill=(255, 190, 120), font=f_s)
        y += 22 * (len(textwrap.wrap(text, 150)) or 1) + 6
        for k, c in enumerate(cl):
            a = am.get(c.asset_id)
            x, yy = (k % cols) * (TW + 6) + 3, y + (k // cols) * (TH + 30)
            try:
                t = Image.open(analyze(a).thumb_path).convert("RGB")
                t.thumbnail((TW, TH))
                im.paste(t, (x, yy))
            except Exception:
                pass
            border = (220, 60, 60) if (c.decision.needs_review) else (80, 160, 90) if (c.decision.match_confidence or 0) >= 0.45 else (90, 90, 100)
            d.rectangle([x - 1, yy - 1, x + TW, yy + TH], outline=border)
            conf = c.decision.match_confidence if after else None
            tag = f"{c.asset_id[:18]} {c.duration_sec:.1f}s" + ("  DLG" if c.dialogue_feature else "") + ("  PAIR" if c.pair_id else "") + (f"  {c.speed_kind}" if c.speed_kind else "")
            d.text((x, yy + TH + 2), tag, fill=(235, 235, 235), font=f_s)
            d.text((x, yy + TH + 15), (f"match {conf:.2f}" if conf is not None else ("context" if after else "")) + (f"  {c.camera_model[-8:]}" if c.camera_model else ""), fill=(160, 200, 255), font=f_s)
        y += ((len(cl) + cols - 1) // cols) * (TH + 30) + 8
    im.save(out, quality=88)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--before")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    m = ProjectManifest.load(a.project)
    kept, _ = prepare_assets(resolve_media_dir(m, None), m)
    am = {x.id: x for x in kept}
    after = NarrativeStoryboard.model_validate_json(Path(a.after).read_text())
    before = NarrativeStoryboard.model_validate_json(Path(a.before).read_text()) if a.before else None
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    L.apply_layout(after)
    if before:
        L.apply_layout(before)
    md: List[str] = []
    for chap in after.chapters:
        if not chap.voiceover:
            continue
        spans = chap.voiceover.sentences or SE.time_sentences(chap.voiceover.script_text, chap.voiceover.duration_sec, chap.voiceover.audio_file_path)
        md.append(f"\n## {chap.chapter_id} {chap.card_title or chap.title}\n")
        md.append("| # | Sentence | Before (on screen) | After (on screen) | Match | Why / flag |")
        md.append("|---|---|---|---|---|---|")
        bchap = next((c for c in before.chapters if c.chapter_id == chap.chapter_id), None) if before else None
        for sp in spans:
            aft = under_sentence(after, chap, sp)
            bef = under_sentence(before, bchap, sp) if (bchap and bchap.voiceover) else []
            fa = lambda cl: ", ".join(f"{c.asset_id}" for c in cl) or "-"
            ids = {c.asset_id: c for c in aft}
            best = ids.get(getattr(sp, "best_asset_id", None) or "")
            why = (best.decision.reasons[-1] if best and best.decision.reasons else getattr(sp, "reason", "")) or ""
            flag = "REVIEW " if getattr(sp, "needs_review", False) else ""
            md.append(f"| {sp.index + 1} | {sp.text} | {fa(bef)} | {fa(aft)} | {getattr(sp, 'confidence', 0.0):.2f} | {flag}{why} |")
        contact_sheet(after, chap, spans, am, out / f"chapter_{chap.chapter_id}.jpg", True)
        if bchap is not None and bchap.voiceover:
            contact_sheet(before, bchap, spans, am, out / f"chapter_{chap.chapter_id}_before.jpg", False)
    (out / "sync_report.md").write_text("\n".join(md))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
