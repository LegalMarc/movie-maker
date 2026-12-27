"""Draft manifest from automatic clustering (``movie-maker init``)."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import List, Optional

from PIL import Image, ImageDraw

from src.core.manifest import Card, Chapter, LatLon, MapSettings, MapSpec, ProjectManifest, Rule, SectionSpec
from src.core.models import LocationCluster, MediaAsset


def contact_sheet(assets: List[MediaAsset], out: Path, cols: int = 6, cell: int = 220, limit: int = 30) -> Optional[Path]:
    """Tile the representative frames of a chapter's assets into one JPEG."""
    from src.curate.dedupe import analyze

    picks = sorted(assets, key=lambda a: -a.star_rating)[:limit]
    picks.sort(key=lambda a: (a.created_at is None, a.created_at))
    if not picks:
        return None
    rows = (len(picks) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell, rows * cell), (18, 18, 18))
    d = ImageDraw.Draw(sheet)
    for i, a in enumerate(picks):
        try:
            im = Image.open(analyze(a).thumb_path).convert("RGB")
            im.thumbnail((cell - 4, cell - 4))
            x, y = (i % cols) * cell + 2, (i // cols) * cell + 2
            sheet.paste(im, (x, y))
            d.text((x + 4, y + 4), a.id[:18], fill=(255, 235, 120))
        except Exception:
            continue
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=82)
    return out


def draft_manifest(clusters: List[LocationCluster], assets: List[MediaAsset], title: str, project_id: str,
                   media_dir: str, sheets_dir: Optional[Path] = None) -> ProjectManifest:
    by_id = {a.id: a for a in assets}
    chapters: List[Chapter] = []
    for i, cl in enumerate(clusters, start=1):
        start = (cl.start_time - timedelta(minutes=1)) if cl.start_time else None
        end = (cl.end_time + timedelta(minutes=1)) if cl.end_time else None
        rule = Rule.model_validate({"date": {"start": start, "end": end}} if start and end else {"anything": True})
        sheet = None
        if sheets_dir is not None:
            p = contact_sheet([by_id[m] for m in cl.media_ids if m in by_id], Path(sheets_dir) / f"{cl.cluster_id}.jpg")
            sheet = str(p) if p else None
        chapters.append(Chapter(
            id=cl.cluster_id, name=cl.name, center=LatLon(lat=cl.lat, lon=cl.lon),
            card=Card(kicker=cl.card_kicker or f"CHAPTER {i}", title=cl.card_title or cl.name, subtitle=None),
            script="", match=rule, map=MapSpec(**{"from": "previous"}), contact_sheet=sheet,
        ))
    return ProjectManifest(
        title=title, project_id=project_id, media_dir=media_dir, chapters=chapters, map=MapSettings(),
        opening_card=Card(title=title, duration_sec=4.5), end_card=Card(title="Thank you", duration_sec=6.0),
        cold_open=SectionSpec(duration_sec=20.0), reprise=SectionSpec(duration_sec=15.0, min_faces=2, max_per_chapter=3),
    )
