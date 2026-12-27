"""
Command-line interface for Movie Maker.

    movie-maker init   --media-dir DIR --out projects/NAME/story.yaml   draft manifest from auto-clustering, then the setup page
    movie-maker init   --apply-setup --out projects/NAME/story.yaml     write the setup page's choices into story.yaml
    movie-maker scan   [--project P | --media-dir DIR]                   list discovered media
    movie-maker curate [--project P | --media-dir DIR]                   ratings, junk and duplicate report
    movie-maker plan   [--project P | --media-dir DIR]                   storyboard summary
    movie-maker render --project P [--resume [RUN_ID]]                   render the film; --resume continues an unfinished run
    movie-maker iterate --project P [--plan-only] [--resume [RUN_ID]]    one review round: ingest, re-plan, render, QA, rebuild the page
    movie-maker preview --project P --chapter ID [--shot N] [--height 540]  one chapter or shot at 540p with the page's decisions applied
    movie-maker jobs list | stop RUN_ID                                  active runs, held model slots, safe stop
    movie-maker captions --project P [--master F] [--embed]              SRT and WebVTT beside the master, optional soft track
    movie-maker metadata --project P --master FILE [--out FILE]          add chapters, tags and provenance to an existing master
    movie-maker handoff --project P [--master F] [--out DIR] [--format fcpxml|otio|both] [--no-stems]
                                                                         timeline (FCPXML, OTIO) and audio stems for Final Cut or Resolve
    movie-maker clean  [--keep N] [--older-than DAYS] [--apply]          free disk space (dry run unless --apply)
    movie-maker index  [--project P | --media-dir DIR] [--idle]         fill the analysis caches in the background
    movie-maker deliver --project P [--master F] --preset NAME ...       youtube-1080, youtube-4k, family-preview, archival from the finished master
    movie-maker selftest [--keep]                                        render a generated ten-asset project end to end and check it (no model, no network)
"""

import json
import logging
from pathlib import Path
from typing import List, Optional

import typer
from rich.console import Console
from rich.table import Table
from typer.core import TyperGroup

from src.core.config import CACHE_DIR, MEDIA_DIR, MUSIC_DIR, OUTPUT_DIR, VOICE_SAMPLE_DIR, WORKSPACE_ROOT
from src.core.manifest import ProjectManifest
from src.director.pipeline import prepare_assets, resolve_media_dir, scan_and_score
from src.director.planner import StoryPlanner
from src.geo.clusterer import GeoClusterer
from src.ingest.scanner import MediaScanner
from src.render.diskbudget import DiskBudgetError


class _OptionalResumeValue(TyperGroup):
    """Typer cannot declare an option whose value is optional. ``--resume`` alone means ``--resume latest``."""

    def parse_args(self, ctx, args):
        args = list(args)
        if "render" in args or "iterate" in args:
            for i, a in enumerate(args):
                if a == "--resume" and (i + 1 == len(args) or args[i + 1].startswith("-")):
                    args[i] = "--resume=latest"
        return super().parse_args(ctx, args)


app = typer.Typer(
    cls=_OptionalResumeValue,
    name="movie-maker",
    help="Automated video memoirs from phone media: manifest-driven chapters, local narration, music and maps.",
)
console = Console()


def _manifest(project: Optional[Path]) -> Optional[ProjectManifest]:
    if project is None:
        return None
    p = Path(project)
    if not p.exists() and (WORKSPACE_ROOT / p).exists():
        p = WORKSPACE_ROOT / p
    if not p.exists() and (WORKSPACE_ROOT / "projects" / str(project)).exists():
        p = WORKSPACE_ROOT / "projects" / str(project)
    return ProjectManifest.load(p)


def _voice_sample(manifest: Optional[ProjectManifest] = None) -> Optional[Path]:
    """The voice reference: the manifest's ``voice: {reference: file}`` when set, else the first sample in sorted order
    (voice.word_render.default_voice_sample), so the choice never depends on directory order."""
    from src.voice.word_render import default_voice_sample
    ref = (manifest.voice or {}).get("reference") if manifest else None
    if ref:
        p = Path(ref)
        for cand in (p, Path(VOICE_SAMPLE_DIR) / p):
            if cand.exists():
                return cand
    return default_voice_sample()


@app.command()
def scan(
    project: Optional[Path] = typer.Option(None, help="Project directory or story.yaml"),
    media_dir: Optional[Path] = typer.Option(None, help="Media folder (overrides the project's)"),
):
    """Scan the media folder, link Live Photos, extract GPS and capture times."""
    m = _manifest(project)
    d = resolve_media_dir(m, media_dir)
    console.print(f"[bold cyan]Scanning[/] {d}")
    assets = MediaScanner(d).scan()
    table = Table(title=f"Discovered media ({len(assets)} items)")
    for col in ("Asset ID", "Type", "Camera", "Dimensions", "Duration", "GPS", "HDR"):
        table.add_column(col)
    for a in assets:
        gps = f"{a.gps_lat:.4f}, {a.gps_lon:.4f}" if a.gps_lat is not None else "none"
        table.add_row(a.id, a.media_type.value, a.camera_model or "", f"{a.width}x{a.height}",
                      f"{a.duration_sec:.1f}s" if a.duration_sec else "", gps, "HLG" if a.is_hdr else "SDR")
    console.print(table)


@app.command()
def curate(
    project: Optional[Path] = typer.Option(None, help="Project directory or story.yaml"),
    media_dir: Optional[Path] = typer.Option(None, help="Media folder (overrides the project's)"),
):
    """Rate assets, drop junk and near-duplicates, print the curation report."""
    m = _manifest(project)
    kept, rep = prepare_assets(resolve_media_dir(m, media_dir), m)
    console.print(rep.summary())
    for g in rep.groups[:40]:
        console.print(f"  kept {', '.join(g.kept)}  dropped {', '.join(g.dropped)}  (max distance {g.max_distance:.2f})")


@app.command()
def plan(
    project: Optional[Path] = typer.Option(None, help="Project directory or story.yaml"),
    media_dir: Optional[Path] = typer.Option(None, help="Media folder (overrides the project's)"),
    duration: float = typer.Option(420.0, help="Target duration in seconds (when no project is given)"),
):
    """Cluster, plan and print the storyboard (narration length estimated from word counts)."""
    m = _manifest(project)
    kept, _ = prepare_assets(resolve_media_dir(m, media_dir), m)
    clusters = GeoClusterer().cluster(kept, m)
    sb = StoryPlanner(duration).plan_storyboard("", clusters, kept, manifest=m)
    console.print(f"[bold green]{sb.title}[/]  planned {sb.actual_duration_sec:.1f}s (target {sb.target_duration_sec:.0f}s)")
    console.print(f"cold open {len(sb.cold_open)} shots, reprise {len(sb.reprise)} shots")
    for ch in sb.chapters:
        vo = f"VO {ch.voiceover.duration_sec:.0f}s" if ch.voiceover else "no VO"
        console.print(f"  {ch.chapter_id}  {ch.card_title or ch.title}: {len(ch.clips)} shots, {vo}")


@app.command()
def init(
    media_dir: Path = typer.Option(MEDIA_DIR, help="Media folder to analyse"),
    out: Path = typer.Option(Path("projects/new_project/story.yaml"), help="Where to write the draft manifest"),
    title: str = typer.Option("Untitled", help="Film title"),
    apply_setup: bool = typer.Option(False, "--apply-setup", help="Do not draft anything: validate review/setup.json (saved by the setup page) and write it into story.yaml. "
                                                                  "The previous story.yaml is kept in review/backups/. Needs only --out."),
    open_page: bool = typer.Option(True, "--open/--no-open", help="Open the setup page in the default browser (use Chrome, Edge or Arc to be able to save into the folder)"),
    voice_dir: Optional[Path] = typer.Option(None, help="Voice sample folder the setup page checks (default: VOICE_SAMPLE_DIR)"),
    allow_draft: bool = typer.Option(False, "--allow-draft", help="With --apply-setup: apply a setup the page autosaved but did not finish"),
    allow_reformat: bool = typer.Option(False, "--allow-reformat", help="With --apply-setup: accept rewriting a story.yaml that has comments (a backup is kept)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="With --apply-setup: show what would change without writing"),
):
    """Draft a manifest from automatic clustering, then open the setup page: name the chapters, map cameras to people, check the voice sample, set the runtime.

    With --apply-setup, write the page's choices into story.yaml (`movie-maker iterate --plan-only` is the next step)."""
    from src.core import safety
    from src.editorial import setup as SU

    story_arg = str(out)   # as typed: the commands the page prints must work from where the owner is
    out = safety.assert_not_in_media(Path(out))
    if apply_setup:
        try:
            rep = SU.apply_setup(out.parent, dry_run=dry_run, allow_draft=allow_draft, allow_reformat=allow_reformat, voice_dir=voice_dir)
        except (SU.SetupError, FileNotFoundError) as e:
            console.print(f"[red]{e}[/]", highlight=False)
            raise typer.Exit(1)
        console.print(rep.summary(), markup=False, highlight=False)
        return

    from src.director.draft import draft_manifest

    safety.register_media_root(media_dir)
    assets, _ = prepare_assets(Path(media_dir), None)
    clusters = GeoClusterer().cluster(assets, None)
    sheets = out.parent / "contact_sheets"
    m = draft_manifest(clusters, assets, title, out.parent.name, str(media_dir), sheets)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(m.dump_yaml(), encoding="utf-8")
    console.print(f"[bold green]Draft manifest[/] {out}  ({len(m.chapters)} chapters)")
    for c in m.chapters:
        console.print(f"  {c.id}: {c.name}  {c.contact_sheet or ''}")
    page = SU.export_setup(out.parent, m, assets, GeoClusterer().cluster(assets, m), voice_dir=Path(voice_dir) if voice_dir else Path(VOICE_SAMPLE_DIR),
                           media_dir=str(media_dir), story_arg=story_arg, say=lambda s: console.print(s, highlight=False))
    console.print(f"\nSetup page: [bold]{page}[/]  (open it in Chrome, Edge or Arc, press Connect folder, and choose {page.parent})", highlight=False)
    if open_page:
        import subprocess
        import sys
        subprocess.run(["open", str(page)] if sys.platform == "darwin" else ["xdg-open", str(page)], check=False)
    console.print(f"When you press Finish setup, apply it with:\n  movie-maker init --apply-setup --out {out}\n"
                  f"then run:\n  movie-maker iterate --plan-only --project {out.parent}", highlight=False)


@app.command()
def render(
    project: Path = typer.Option(..., help="Project directory or story.yaml"),
    media_dir: Optional[Path] = typer.Option(None, help="Media folder (overrides the project's)"),
    output_filename: Optional[str] = typer.Option(None, help="Output filename (default from the manifest)"),
    skip_music: bool = typer.Option(False, help="Mix without a score (no generation)"),
    cue_sheet: bool = typer.Option(False, help="Compose the score from the manifest palette with the cue-sheet composer (runs ACE-Step)"),
    score_wav: Optional[Path] = typer.Option(None, help="Use this existing score WAV instead of composing one"),
    allow_qa_fail: bool = typer.Option(
        False, "--allow-qa-fail",
        help="Exit 0 even when the film QA fails. The master is written either way and the failures are recorded in "
             "render.json; without this flag a failed QA exits 1 with the failing checks listed."),
    allow_low_disk: bool = typer.Option(False, "--allow-low-disk", help="Render although the disk check says the picture will not fit (it only warns). Use it when you know most of the cache is there already; the check counts what is still missing, not Time Machine snapshots."),
    regen_music: bool = typer.Option(False, "--regen-music", help="Generate every score cue whose length changed instead of time-stretching its cached render (a cue within 3 percent of a cached render is stretched by default)"),
    allow_fallback: Optional[List[str]] = typer.Option(
        None, "--allow-fallback",
        help="Accept a quality fallback instead of failing (repeatable): say_voice (robot narration when F5 fails or "
             "there is no voice sample), osm_tiles (street tiles for missing satellite tiles). Used ones are listed in render.json."),
    resume: Optional[str] = typer.Option(
        None, "--resume", metavar="[RUN_ID]",
        help="Continue the newest unfinished run of this project (`--resume`), or the run id given (`--resume RUN_ID`). Stages whose inputs "
             "and outputs are unchanged are reused. Without it a new run starts."),
    resume_ignore_code: bool = typer.Option(
        False, "--resume-ignore-code", help="With --resume: a change to the code under src/ alone does not re-run stages."),
):
    """Render the film: scan, curate, plan, compose the score, render picture and sound, master."""
    from src.core.fallbacks import KNOWN_FALLBACKS
    from src.core.jobs import register_run
    from src.render.checkpoint import ResumeError, checkpoint_scope
    from src.render.render_run import run_render

    from src.core import codeid
    codeid.prime()     # every fingerprint of this run describes the code this process imported, even if a file is edited while it renders
    m = _manifest(project)
    bad = [k for k in (allow_fallback or []) if k not in KNOWN_FALLBACKS]
    if bad:
        raise typer.BadParameter(f"unknown fallback {bad}; known: {sorted(KNOWN_FALLBACKS)}", param_hint="--allow-fallback")
    # registered so `movie-maker jobs list/stop` can find this render and stop it without touching other streams' processes
    with register_run("render"):
        try:
            ckpt = checkpoint_scope(getattr(m, "project_id", "") or "project", resume=resume, say=console.print,
                                    ignore_code=resume_ignore_code)
        except ResumeError as e:
            raise typer.BadParameter(str(e), param_hint="--resume")
        _attach_status(ckpt, m, "render")
        try:
            with ckpt:
                result = run_render(m, resolve_media_dir(m, media_dir), output_filename or m.output_filename,
                                    voice_sample=_voice_sample(m), skip_music=skip_music, console=console,
                                    cue_sheet=cue_sheet, score_wav=score_wav, allow_fallbacks=allow_fallback or [], regen_music=regen_music,
                                    allow_qa_fail=allow_qa_fail, allow_low_disk=allow_low_disk)
                ckpt.finish({k: result.get(k) for k in ("output", "duration_sec", "shots")})
        except DiskBudgetError as e:
            _exit_for_disk(e)
    console.print(f"run {ckpt.run_id}: {ckpt.state_path}")
    console.print(f"\n[bold green]Finished:[/] {result['output']}")
    console.print(json.dumps({k: result[k] for k in ("duration_sec", "shots", "master")}, indent=1, default=str))
    _exit_if_qa_blocked(result)


def _exit_for_disk(e) -> None:
    """The render stopped because the disk cannot hold it (``render.diskbudget``): print the whole explanation, exit 3. Nothing is lost:
    what was rendered stays and ``--resume`` continues once there is space."""
    console.print(str(e), markup=False, highlight=False, style="bold red")
    raise typer.Exit(3)


def _exit_if_qa_blocked(result: dict) -> None:
    """Exit 1 listing the failed checks when the film QA of a master blocked the render: the SDR master's (``qa``) or the HDR master's
    (``qa_hdr``, a project with an HDR output). ``--allow-qa-fail`` is recorded in the result and covers both."""
    blocked = [(label, result.get(key) or {}) for key, label in (("qa", "master"), ("qa_hdr", "HDR master")) if (result.get(key) or {}).get("blocked")]
    for label, qa in blocked:
        console.print(f"[bold red]QA FAILED[/] {len(qa['failed'])} check(s) of the {label}. It was written but is not releasable:")
        for f in qa["failed"]:
            console.print(f"  [red]FAIL[/] {f['name']}: {f['detail']}")
    if blocked:
        raise typer.Exit(1)


def _attach_status(ckpt, manifest, command: str):
    """Write projects/<name>/review/status.json from this run's stage changes (the review page shows it)."""
    if getattr(manifest, "root", None):
        from src.core.status import attach
        attach(ckpt, Path(manifest.root) / "review", command)


@app.command()
def iterate(
    project: Path = typer.Option(..., help="Project directory or story.yaml"),
    plan_only: bool = typer.Option(False, "--plan-only", help="Stop after the re-plan and rebuild the review page from the plan: nothing is rendered. "
                                   "This is what an agent runs before the owner has seen the plan."),
    media_dir: Optional[Path] = typer.Option(None, help="Media folder (overrides the project's)"),
    output_filename: Optional[str] = typer.Option(None, help="Output filename (default from the manifest)"),
    skip_music: bool = typer.Option(False, help="Mix without a score (no generation)"),
    cue_sheet: bool = typer.Option(False, help="Compose the score from the manifest palette with the cue-sheet composer (runs ACE-Step)"),
    score_wav: Optional[Path] = typer.Option(None, help="Use this existing score WAV instead of composing one"),
    allow_fallback: Optional[List[str]] = typer.Option(None, "--allow-fallback", help="Accept a quality fallback instead of failing (repeatable), as for render"),
    allow_low_disk: bool = typer.Option(False, "--allow-low-disk", help="Render although the disk check says the picture will not fit (it only warns), as for render"),
    keep_lock: bool = typer.Option(False, "--keep-lock", help="The re-plan honours the manifest's plan lock (the dry run ignores it by default)"),
    allow_qa_fail: bool = typer.Option(False, "--allow-qa-fail", help="Exit 0 even when the film QA of a master (the SDR or the HDR one) fails, as for render. Without it the round still builds the page, then exits 1 listing the failed checks."),
    asr: bool = typer.Option(True, "--asr/--no-asr", help="The page build transcribes narration and clip dialogue (cached)"),
    resume: Optional[str] = typer.Option(
        None, "--resume", metavar="[RUN_ID]",
        help="Continue the newest unfinished iterate run of this project (`--resume`), or the run id given. A step whose inputs are unchanged is skipped and says why."),
    resume_ignore_code: bool = typer.Option(False, "--resume-ignore-code", help="With --resume: a change to the code under src/ alone does not re-run stages."),
):
    """One review round: ingest the page's decisions, re-plan, render, QA, rebuild and export the review page.

    Every step is a checkpoint of one run; render options are those of `render` (repeat them when resuming)."""
    from src.core.fallbacks import KNOWN_FALLBACKS
    from src.core.jobs import register_run
    from src.render.checkpoint import ResumeError, checkpoint_scope
    from src.render.iterate import IterateError, run_iterate

    from src.core import codeid
    codeid.prime()     # every fingerprint of this run describes the code this process imported, even if a file is edited while it renders
    m = _manifest(project)
    bad = [k for k in (allow_fallback or []) if k not in KNOWN_FALLBACKS]
    if bad:
        raise typer.BadParameter(f"unknown fallback {bad}; known: {sorted(KNOWN_FALLBACKS)}", param_hint="--allow-fallback")
    if plan_only and (cue_sheet or score_wav or skip_music):
        console.print("[yellow]--plan-only renders nothing: the score options are ignored[/]")
    with register_run("iterate"):       # `movie-maker jobs stop` can stop it safely
        try:
            ckpt = checkpoint_scope(getattr(m, "project_id", "") or "project", resume=resume, say=console.print,
                                    ignore_code=resume_ignore_code, command="iterate")
        except ResumeError as e:
            raise typer.BadParameter(str(e), param_hint="--resume")
        _attach_status(ckpt, m, "iterate")
        try:
            with ckpt:
                res = run_iterate(m, resolve_media_dir(m, media_dir), output_filename or m.output_filename, voice_sample=_voice_sample(m),
                                  plan_only=plan_only, skip_music=skip_music, cue_sheet=cue_sheet, score_wav=score_wav,
                                  allow_fallbacks=allow_fallback or [], keep_lock=keep_lock, asr=asr, console=console, allow_qa_fail=allow_qa_fail,
                                  allow_low_disk=allow_low_disk)
                ckpt.finish({"plan_only": plan_only, "output": res.get("output"), "page": res.get("page"),
                             "qa_passed": (res.get("qa") or {}).get("passed")})
        except IterateError as e:
            console.print(f"[bold red]iterate stopped:[/] {e}")
            raise typer.Exit(1)
        except DiskBudgetError as e:
            _exit_for_disk(e)
    console.print(f"run {ckpt.run_id}: {ckpt.state_path}")
    for s in res["steps"]:
        console.print(f"  {s['stage']}: {s['action']}" + (f" ({s['reason']})" if s["reason"] else ""), markup=False, highlight=False)
    qa = res.get("qa")
    if qa:
        console.print(f"QA: {'pass' if qa['passed'] else 'FAIL'}: " + "; ".join(f"{k} {v.get('summary', '')}" for k, v in qa["hooks"].items()), markup=False, highlight=False)
    if res.get("output"):
        console.print(f"master: {res['output']}", markup=False, highlight=False)
    console.print(f"review page: {res['page']}", markup=False, highlight=False)
    if res.get("render"):
        _exit_if_qa_blocked(res["render"])


@app.command()
def preview(
    project: Path = typer.Option(..., help="Project directory or story.yaml"),
    chapter: str = typer.Option(..., help="Chapter id, e.g. cluster_3"),
    shot: Optional[int] = typer.Option(None, help="1-based place of one shot in the chapter: the preview is that shot with the one before and after it"),
    height: int = typer.Option(540, help="Preview height in pixels (width follows the film's aspect)"),
    media_dir: Optional[Path] = typer.Option(None, help="Media folder (overrides the project's)"),
    out: Optional[Path] = typer.Option(None, help="Output file (default: <project>/review/media/previews/<chapter>[_s<N>].mp4)"),
    from_render: Optional[str] = typer.Option(None, "--from-render", help="Take the score, chapter spans and loudness from this render (the stem of its .storyboard.json in the output folder) instead of the newest"),
    score_wav: Optional[Path] = typer.Option(None, help="Use this score WAV (the whole film's) instead of the last render's"),
    no_music: bool = typer.Option(False, "--no-music", help="No score under the preview"),
    ignore_lock: bool = typer.Option(False, "--ignore-lock", help="Plan without the manifest's plan lock (chapter lengths follow the material; a full render honours the lock)"),
):
    """Render one chapter, or one shot with its neighbours, at 540p in about a minute: the real plan with the review page's
    decisions applied in memory, the film's own picture and sound engine, the cached narration, and the last render's score cut
    to the chapter. Writes only the preview file; nothing is synthesized and no model runs."""
    from src.core.jobs import register_run
    from src.render import preview as PV

    m = _manifest(project)
    d = Path(m.root)
    PV.use_preview_codec()
    try:
        req = PV.parse_request({"chapter": chapter, "shot": shot, "height": height})
        session = PV.PreviewSession(d, media_dir=resolve_media_dir(m, media_dir), voice_sample=_voice_sample(m), from_render=from_render,
                                    score_wav=score_wav, no_music=no_music, keep_lock=not ignore_lock,
                                    say=lambda msg: console.print(msg, markup=False, highlight=False))
        with register_run("preview"):
            res = PV.run_preview(session, req, say=lambda msg: console.print(msg, markup=False, highlight=False), out=out)
    except PV.PreviewError as e:
        console.print(f"[red]preview failed:[/] {e}")
        raise typer.Exit(1)
    console.print(f"[bold green]Preview[/] {res.output}  {res.duration_sec:.1f} s at {res.plan['size'][0]}x{res.plan['size'][1]} in {res.seconds:.0f} s")
    console.print("  " + ", ".join(f"{k} {v:.0f} s" for k, v in res.stage_seconds.items()), markup=False, highlight=False)
    for n in res.notes:
        console.print(f"  note: {n}", markup=False, highlight=False)


@app.command()
def qa(
    project: Path = typer.Option(..., help="Project directory or story.yaml"),
    master: Optional[Path] = typer.Option(None, help="The master to check (default: the manifest's output file in the output folder)"),
    storyboard: Optional[Path] = typer.Option(None, help="Its storyboard JSON (default: <master>.storyboard.json beside it)"),
    json_out: Optional[Path] = typer.Option(None, "--json", help="Write the full report to this JSON file"),
):
    """Film-aware QA of a rendered master: sideways and repeated shots, frozen and black frames, clicks, dialogue over
    narration, loudness by section, title-safe text and the generic delivery validator. Exits 1 on any FAIL."""
    from src.qa.film_qa import load_render, load_spec, load_storyboard, run_qa, write_report
    from src.qa.results import Status

    m = _manifest(project)
    path = Path(master) if master else Path(OUTPUT_DIR) / m.output_filename
    if not path.exists():
        raise typer.BadParameter(f"master not found: {path}", param_hint="--master")
    sb = load_storyboard(path, storyboard)
    report = run_qa(path, sb, render=load_render(path), spec=load_spec(m), manifest=m, say=console.print)
    colour = {Status.PASS: "green", Status.WARN: "yellow", Status.FAIL: "red"}
    table = Table(title=f"film QA: {path.name}")
    table.add_column("Check")
    table.add_column("Status")
    table.add_column("Detail", overflow="fold")
    for r in report.results:
        table.add_row(r.name, f"[{colour[r.status]}]{r.status.value}[/]", r.detail)
    console.print(table)
    out = write_report(report, path, json_out)
    c = report.counts
    console.print(f"{c['PASS']} pass, {c['WARN']} warn, {c['FAIL']} fail in {report.seconds:.0f} s; report {out}")
    raise typer.Exit(report.exit_code)



@app.command()
def doctor(
    as_json: bool = typer.Option(False, "--json", help="Print the results as JSON instead of a table"),
):
    """Check this machine can run the pipeline: ffmpeg build, models, fonts, media, disk, memory, Vision. Exits 1 on any FAIL."""
    from src.core.doctor import Status, run_checks

    report = run_checks()
    if as_json:
        typer.echo(json.dumps(report.as_dict(), indent=2))
        raise typer.Exit(report.exit_code)
    colour = {Status.PASS: "green", Status.WARN: "yellow", Status.FAIL: "red"}
    table = Table(title="movie-maker doctor")
    table.add_column("Check")
    table.add_column("Status")
    table.add_column("Detail", overflow="fold")
    for r in report.results:
        table.add_row(r.name, f"[{colour[r.status]}]{r.status.value}[/]", r.detail)
    console.print(table)
    for r in report.results:
        if r.status is not Status.PASS and r.hint:
            console.print(f"[{colour[r.status]}]{r.status.value}[/] {r.name}: {r.hint}")
    c = report.counts
    console.print(f"{c['PASS']} pass, {c['WARN']} warn, {c['FAIL']} fail")
    raise typer.Exit(report.exit_code)


@app.command()
def selftest(
    keep: bool = typer.Option(False, "--keep", help="Keep the scratch folder (several GB of ProRes intermediates) and print where it is"),
    workdir: Optional[Path] = typer.Option(None, help="Use this empty folder as the scratch directory (kept)"),
    as_json: Optional[Path] = typer.Option(None, "--json", help="Also write the results to this JSON file"),
):
    """Render a generated ten-asset project end to end and check it: the real render command, ProRes groups, film QA,
    chapters, captions, resume. No model and no network is used (the narration is the `say_voice` fallback). Exits 1 on any FAIL."""
    from src.core.selftest import SelfTestUnavailable, run_selftest

    try:
        res = run_selftest(workdir, keep=keep, say=lambda m: console.print(f"[dim]{m}[/]"))
    except SelfTestUnavailable as e:
        console.print(f"[yellow]selftest cannot run on this machine:[/] {e}")
        raise typer.Exit(2)
    table = Table(title="movie-maker selftest")
    table.add_column("Check")
    table.add_column("Status")
    table.add_column("Detail", overflow="fold")
    for c in res.checks:
        table.add_row(c.name, "[green]PASS[/]" if c.ok else "[red]FAIL[/]", c.detail)
    console.print(table)
    t = res.timings
    console.print("time: " + ", ".join(f"{k} {v:.0f} s" for k, v in t.items()) + f", total {res.seconds:.0f} s")
    if res.workdir:
        console.print(f"scratch folder kept: {res.workdir}", markup=False, highlight=False)
    if as_json:
        Path(as_json).write_text(json.dumps(res.as_dict(), indent=1))
    n_fail = len(res.failed)
    console.print(f"[bold {'green' if res.passed else 'red'}]{'PASS' if res.passed else 'FAIL'}[/]: {len(res.checks) - n_fail} of {len(res.checks)} checks passed")
    raise typer.Exit(0 if res.passed else 1)


@app.command()
def captions(
    project: Path = typer.Option(..., help="Project directory or story.yaml"),
    master: Optional[Path] = typer.Option(None, help="The rendered MP4 (default: the project's output file); its .storyboard.json and .render.json must sit beside it"),
    embed: bool = typer.Option(False, help="Also write <stem>.subs.mp4: a copy with the captions as a soft mov_text track (the master is never touched)"),
):
    """Captions for the narration and the clips' own dialogue: <stem>.srt and <stem>.vtt beside the master."""
    from src.render import captions as C

    m = _manifest(project)
    master = Path(master) if master else Path(OUTPUT_DIR) / m.output_filename
    if not master.exists():
        console.print(f"[red]Master not found:[/] {master}")
        raise typer.Exit(1)
    res = C.build_for_master(master, m)
    srt, vtt = C.write_sidecars(master, res.cues)
    console.print(f"[bold green]Captions[/] {len(res.cues)} cues ({res.stats['narration_cues']} narration, {res.stats['dialogue_cues']} dialogue)")
    console.print(f"  {srt}\n  {vtt}")
    for n in res.notes:
        console.print(f"  [yellow]note:[/] {n}")
    for p in res.problems:
        console.print(f"  [red]rule:[/] {p}")
    if embed:
        console.print(f"  {C.embed_subtitles(master, srt)}")


@app.command()
def metadata(
    project: Path = typer.Option(..., help="Project directory or story.yaml"),
    master: Path = typer.Option(..., help="Rendered master MP4; its .storyboard.json and .render.json sit beside it"),
    out: Optional[Path] = typer.Option(None, help="Output file (default: <master stem>.meta.mp4 beside the master). Never the master itself"),
    storyboard: Optional[Path] = typer.Option(None, help="Storyboard JSON (default: beside the master)"),
    render: Optional[Path] = typer.Option(None, help="Render JSON (default: beside the master)"),
    force: bool = typer.Option(False, help="Replace the output file if it exists"),
):
    """Stream-copy a finished master into a new file with chapter markers, title, date, place and provenance. No re-encode."""
    from src.render.metadata import apply_to_master

    m = _manifest(project)
    r = apply_to_master(m, Path(master), out, storyboard, render, force=force)
    console.print(f"[bold green]Wrote[/] {r['output']}")
    console.print(f"YouTube description: {r['youtube_file']}")
    for c in r["chapters"]:
        console.print(f"  {c.start_sec:8.2f}  {c.title}")
    console.print(f"tags: {', '.join(r['tags'])}, provenance ({r['provenance_bytes']} bytes)")
    for w in r["warnings"]:
        console.print(f"[yellow]warning:[/] {w}")


@app.command()
def handoff(
    project: Path = typer.Option(..., help="Project directory or story.yaml"),
    master: Optional[Path] = typer.Option(None, help="The rendered MP4 (default: the project's output file); its .storyboard.json and .render.json must sit beside it"),
    out: Optional[Path] = typer.Option(None, help="Where to put <stem>.handoff/ (default: beside the master). Never inside the media folder"),
    fmt: str = typer.Option("both", "--format", help="fcpxml | otio | both"),
    stems: bool = typer.Option(True, "--stems/--no-stems", help="Build the audio stems (a few minutes). --no-stems rewrites the timelines only and keeps stems already in the folder"),
    score: Optional[Path] = typer.Option(None, help="The score WAV the render used (default: found from the render report or the project's cue-sheet score)"),
):
    """Hand the film to an editor: FCPXML 1.10 and OTIO timelines of the cut and separate audio stems (narration, dialogue, music, ambience).

    Reads what the render wrote; renders no picture. Media is referenced at its original path, never copied."""
    from src.handoff.run import FORMATS, HandoffError, build_handoff

    if fmt not in FORMATS:
        raise typer.BadParameter(f"one of {', '.join(FORMATS)}", param_hint="--format")
    m = _manifest(project)
    master = Path(master) if master else Path(OUTPUT_DIR) / m.output_filename
    if not master.with_suffix(".storyboard.json").exists():
        console.print(f"[red]No storyboard beside the master:[/] {master.with_suffix('.storyboard.json')}")
        raise typer.Exit(1)
    resolve_media_dir(m, None)   # registers the media folder, so nothing can be written into it
    try:
        res = build_handoff(m, master, Path(out) if out else master.parent, fmt=fmt, stems=stems, score=score,
                            say=lambda msg: console.print(msg, markup=False, highlight=False))
    except (HandoffError, ValueError) as e:
        console.print(f"[red]Hand-off failed:[/] {e}")
        raise typer.Exit(1)
    s = res.summary
    console.print(f"[bold green]Hand-off[/] {res.out_dir}")
    console.print(f"  {s['shots']} shots, {s['total_frames']} frames ({s['total_seconds']:.1f} s) at {s['frame_rate']} fps, "
                  f"{s['retimed_shots']} retimed, {s['dissolves']} dissolves, {s['dips']} dips, {s['chapters']} chapters")
    for f in res.files:
        console.print(f"  {f}")
    if res.stems and res.stems.get("null_test"):
        nt = res.stems["null_test"]
        console.print(f"  stems null test: residual {nt['residual_rms_dbfs']:.1f} dBFS RMS against the pre-master mix")
    for w in res.warnings:
        console.print(f"  [yellow]warning:[/] {w}")


@app.command()
def clean(
    keep: int = typer.Option(3, help="Masters to keep per project and lineage (the newest by modification time; masters a review run uses are always kept)"),
    older_than: float = typer.Option(14.0, "--older-than", help="Only render intermediates older than this many days are offered"),
    include_legacy: bool = typer.Option(False, "--include-legacy", help="Also offer cache files only the v1 to v4 pipeline wrote (no current code reads them)"),
    apply: bool = typer.Option(False, "--apply", help="Delete. Without it this only prints what would go"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="List every file, not the first few of each category"),
):
    """Free disk space: old renders, rebuildable render intermediates and stale generated colour tables. Dry run unless --apply.

    Analysis, voice and music caches, JSON files and everything under projects/ (the review folder with its history and
    backups) are never offered. See src/core/cleanup.py."""
    from src.core import cleanup as CL

    out = typer.echo   # plain lines: no wrapping, easy to paste

    refs, ids = CL.gather_references(WORKSPACE_ROOT, OUTPUT_DIR, say=out)
    notes: list = []
    from src.render import color as _color
    items = CL.plan_cleanup(OUTPUT_DIR, CACHE_DIR, refs, keep=keep, older_than_days=older_than, include_legacy=include_legacy,
                            project_ids=ids, notes=notes, lut_dir=_color.LUT_DIR)
    out(f"Cleanup {'APPLY' if apply else 'plan (dry run, nothing is deleted)'}: keep {keep} newest masters per lineage, "
        f"render intermediates older than {older_than:g} days, legacy files {'included' if include_legacy else 'not offered'}")
    out(f"outputs {OUTPUT_DIR}\ncache   {CACHE_DIR}")
    if refs.storyboards:
        out("newest storyboard per project: " + ", ".join(f"{k}: {v}" for k, v in refs.storyboards.items()))
    if refs.has_storyboard:
        out(f"the newest storyboards use {len(refs.clip_files)} cached shot clip(s) ({len(refs.clip_ids_unresolved)} clip id(s) whose key could not be computed are kept by id), "
            f"{sum(len(v) for v in refs.mezz_needs.values())} mezzanine range(s), "
            f"{len(refs.conv_files)} decoded still(s), {len(refs.audio_clip_files)} clip audio file(s)")
    if refs.master_stems:
        out(f"masters a review run uses (always kept): {', '.join(sorted(refs.master_stems))}")
    for n in notes:
        out("note: " + n)
    by_cat: dict = {}
    for c in items:
        by_cat.setdefault(c.category, []).append(c)
    out()
    for cat in CL.CATEGORIES:
        rows = by_cat.get(cat, [])
        out(f"{cat}: {len(rows)} file(s), {CL.human(sum(r.bytes for r in rows))}")
        for r in (rows if verbose else rows[:5]):
            out(f"    {CL.human(r.bytes):>9}  {r.path}  ({r.reason})")
        if not verbose and len(rows) > 5:
            out(f"    ... {len(rows) - 5} more (--verbose lists all)")
    total = sum(c.bytes for c in items)
    out(f"\nTOTAL {'to free' if not apply else 'planned'}: {len(items)} file(s), {CL.human(total)}")

    out("\nCache inventory (everything in the cache, with what happens to it)")
    inv = CL.cache_inventory(CACHE_DIR)
    for r in inv:
        out(f"  {CL.human(r.bytes):>9}  {r.files:>6} file(s)  {r.name:<22} {r.kind:<12} {r.action}")
    out(f"  {CL.human(sum(r.bytes for r in inv)):>9}  cache total")

    out("\nReview folders (report only, never offered: history, backups and decisions are kept)")
    for proj, sizes in CL.review_report(WORKSPACE_ROOT / "projects").items():
        out(f"  {proj}/review: {CL.human(sum(sizes.values()))}")
        for k, v in sorted(sizes.items(), key=lambda kv: -kv[1]):
            out(f"    {CL.human(v):>9}  {k}")

    if apply:
        res = CL.apply_plan(items, [Path(OUTPUT_DIR), Path(CACHE_DIR), Path(_color.LUT_DIR)], WORKSPACE_ROOT)
        out(f"\nDeleted {len(res.deleted)} file(s), freed {CL.human(res.freed)}; refused {len(res.refused)}, errors {len(res.errors)}")
        for pth, why in res.refused[:20]:
            out(f"  refused {pth}: {why}")
        for pth, why in res.errors[:20]:
            out(f"  error {pth}: {why}")
        removed, why = CL.prune_lease_files()
        out(f"Cache lease files (the empty lock files of the lean cache): " + (f"removed {removed}" if not why else f"kept, {why}"))
        if res.errors or res.refused:
            raise typer.Exit(1)
    else:
        from src.render import cachelease
        n_lease = len(cachelease.lease_files())
        if n_lease:
            out(f"\nCache lease files (empty lock files of the lean cache): {n_lease}, removed by --apply when no render is running")
        out("\nDry run: nothing was deleted. Add --apply to delete the files listed above.")


@app.command()
def index(
    project: Optional[Path] = typer.Option(None, help="Project directory or story.yaml"),
    media_dir: Optional[Path] = typer.Option(None, help="Media folder (overrides the project's)"),
    idle: bool = typer.Option(False, "--idle", help="Run only while the machine is idle (no keyboard or mouse for --idle-minutes, on AC power, "
                                                    "no other registered run, model slot free); pause after the current asset otherwise"),
    stages: Optional[List[str]] = typer.Option(None, "--stages", help="Stages to run, repeatable or comma separated "
                                                                      "(default: every stage except captions). See the table printed by --dry-run"),
    max_minutes: Optional[float] = typer.Option(None, "--max-minutes", help="Stop cleanly after this many minutes"),
    idle_minutes: float = typer.Option(10.0, "--idle-minutes", help="Minutes without keyboard or mouse that count as idle (with --idle)"),
    poll_seconds: float = typer.Option(30.0, "--poll-seconds", help="How often a paused --idle run looks at the machine again"),
    workers: Optional[int] = typer.Option(None, help="Assets analysed in parallel by the Vision and video stages (default 1 with --idle, else 4)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print cached and missing counts per stage and compute nothing"),
):
    """Pre-index the library: fill the analysis caches the planner reads, so planning and rendering do not pay for analysis.

    Resumable: every stage skips assets whose cache entry exists. Transcription runs only on the speech windows the
    cheap speech gate finds. The captions stage (--stages captions) has the local Splash server load its 27 GB vision model."""
    from src.core.idle import IdleGate
    from src.core.jobs import list_runs, register_run
    from src.curate import indexer as IX

    names = [n.strip() for chunk in (stages or []) for n in chunk.split(",") if n.strip()]
    try:
        chosen = IX.select_stages(names)
    except ValueError as e:
        raise typer.BadParameter(str(e), param_hint="--stages")
    m = _manifest(project)
    d = resolve_media_dir(m, media_dir)
    assets = IX.load_assets(d, m)
    console.print(f"[bold cyan]Index[/] {d}: {len(assets)} assets, stages {', '.join(s.name for s in chosen)}")

    table = Table(title="Analysis caches" + (" (dry run, nothing computed)" if dry_run else " before this run"))
    for col in ("Stage", "Assets", "Cached", "Missing", "Not yet known", "Not applicable"):
        table.add_column(col, justify="left" if col == "Stage" else "right")
    for c in IX.sweep(assets, chosen):
        table.add_row(c.name, str(c.total), str(c.done), str(c.missing), str(c.unknown) if c.unknown else "", str(c.skip) if c.skip else "")
    console.print(table)
    if dry_run:
        return

    with register_run("index") as run:
        if any(r.get("name") == "index" and r.get("run_id") != run.run_id for r in list_runs()):
            console.print("[yellow]another index run is active (see `movie-maker jobs list`); not starting a second one[/]")
            return
        gate = IdleGate(idle_minutes * 60, own_run_id=run.run_id, poll_sec=poll_seconds) if idle else None
        summary = IX.run_index(assets, chosen, idle_gate=gate, max_minutes=max_minutes,
                               workers=workers or (1 if idle else 4), log=lambda m: console.print(m, markup=False, highlight=False))
    done = Table(title="Index summary" + (f" (stopped: {summary.stopped})" if summary.stopped else ""))
    for col in ("Stage", "Computed", "Failed", "Seconds", "Note"):
        done.add_column(col, justify="left" if col in ("Stage", "Note") else "right")
    for c in summary.stages:
        done.add_row(c.name, str(c.computed), str(c.failed), f"{c.seconds:.0f}", c.note)
    console.print(done)
    console.print(f"{summary.computed} computed, {summary.failed} failed in {summary.seconds / 60:.1f} min"
                  + ("" if summary.complete else "; the next run resumes where this one stopped"))


@app.command()
def deliver(
    project: Path = typer.Option(..., help="Project directory or story.yaml"),
    master: Optional[Path] = typer.Option(None, help="The finished master MP4 (default: the project's output file)"),
    preset: List[str] = typer.Option(..., help="Preset name, repeatable: youtube-1080, youtube-4k (needs a 2160p master), family-preview, archival, appletv-hdr and tv-4k-hdr (read the HDR master <stem>.hdr.mp4, on by default; tv-4k-hdr is the 4K HLG file for a TV and needs a 2160p master; social-9x16 and social-4x5 are not built yet)"),
    force: bool = typer.Option(False, help="Replace outputs that exist"),
):
    """Encode delivery files from the finished master (never a re-render): <stem>.<preset>.mp4 beside it, archival as a folder."""
    from src.core.jobs import register_run
    from src.render import delivery as D

    m = _manifest(project)
    master = Path(master) if master else Path(OUTPUT_DIR) / m.output_filename
    try:
        with register_run("deliver"):
            results = D.deliver(master, preset, force=force, say=console.print, slots=True)
    except D.DeliveryError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(1)
    for r in results:
        line = f"[bold green]{r['preset']}[/] {r['output']}  {r['bytes'] / 1e6:.1f} MB"
        if "loudness_I" in r:
            line += f"  {r['width']}x{r['height']} {r['video_codec']}  {r['bitrate_kbps']:.0f} kbps  {r['loudness_I']:.1f} LUFS  {r['true_peak']:.2f} dBTP"
        console.print(line)


from src.voice.cli import voice_app  # noqa: E402

app.add_typer(voice_app, name="voice")

from src.editorial.cli import review_app  # noqa: E402

app.add_typer(review_app, name="review")

from src.core.jobs_cli import jobs_app  # noqa: E402

app.add_typer(jobs_app, name="jobs")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    app()
