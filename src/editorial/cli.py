"""``movie-maker review ...``: the edit database and the local review page."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Optional, Tuple

import typer
from rich.console import Console

from src.core.config import WORKSPACE_ROOT

review_app = typer.Typer(name="review", help="Edit database and the local review page (no server needed).")
console = Console()


def project_dir(project: Path) -> Path:
    p = Path(project)
    for cand in (p, WORKSPACE_ROOT / p, WORKSPACE_ROOT / "projects" / str(project)):
        if cand.exists():
            return cand.parent if cand.is_file() else cand
    raise typer.BadParameter(f"project not found: {project}")


@review_app.command("build")
def build(
    project: Path = typer.Option(..., help="Project directory, name or story.yaml"),
    storyboard: Optional[Path] = typer.Option(None, help="Storyboard JSON (default: data/outputs/<output stem>.storyboard.json)"),
    render: Optional[Path] = typer.Option(None, help="Render JSON next to the storyboard (default: found by name)"),
    run_id: Optional[str] = typer.Option(None, help="Run id (default: the storyboard's file stem)"),
    label: Optional[str] = typer.Option(None, help='Name shown in the page header, e.g. "v6 plan"'),
    asr: bool = typer.Option(True, help="Transcribe the narration and the clips' dialogue (cached)"),
    all_videos: bool = typer.Option(False, help="Also transcribe every video the cut does not use (slow, cached). Without it the Library detects likely speech with the sound classifier instead"),
    ratings: bool = typer.Option(True, help="Read star ratings from the originals' metadata"),
    export: bool = typer.Option(False, help="Also export the review page when the database is built"),
):
    """Populate edit.sqlite from a rendered cut, or from an unrendered plan (a storyboard with no render JSON).

    Earlier runs stay in the database and in the page's run switcher; human decisions carry over by asset id."""
    from src.editorial.build import build_project

    d = project_dir(project)
    rep = build_project(d, storyboard=storyboard, render=render, run_id=run_id, label=label, asr=asr, all_videos=all_videos,
                        read_ratings=ratings, say=console.print)
    for w in rep.warnings:
        console.print(f"[yellow]warning:[/] {w}")
    if export:
        from src.editorial.export import export_review
        console.print(f"[bold green]{export_review(d, say=console.print)}[/]")


@review_app.command("export")
def export(
    project: Path = typer.Option(..., help="Project directory, name or story.yaml"),
    proxies: bool = typer.Option(True, help="Make a 540p proxy clip for every video shot"),
    run_id: Optional[str] = typer.Option(None, help="Run to export (default: the current one)"),
    library: bool = typer.Option(True, help="Also make a thumbnail and a full-clip proxy for EVERY asset (the Library tab); cached"),
    library_proxies: bool = typer.Option(True, help="With --library: also the full-clip proxy of videos the cut does not use (the slow part; cached, so it can run later)"),
    film: bool = typer.Option(True, help="Also make a 540p proxy of each rendered run's master for the page's film player (cached by the master's size and mtime; runs without a master are skipped)"),
    grade: bool = typer.Option(True, help="Also make the Grade tab's files for the current run: a before and after picture of every shot, scopes, the automatic correction and its reasons (cached; measures shots the render has not measured yet)"),
):
    """Write projects/<name>/review/: thumbnails, proxies, snapshot and the page."""
    from src.editorial.export import export_review

    out = export_review(project_dir(project), run_id=run_id, proxies=proxies, library=library, library_proxies=library_proxies, film=film, grade=grade, say=console.print)
    console.print(f"\nOpen in Chrome, Edge or Arc:\n  [bold]{out}[/]")


@review_app.command("watch")
def watch(
    project: Path = typer.Option(..., help="Project directory, name or story.yaml"),
    media_dir: Optional[Path] = typer.Option(None, help="Media folder (overrides the project's)"),
    voice: bool = typer.Option(True, "--voice/--no-voice", help="Also serve the Pronunciation tab (renders words in the cloned voice)"),
    previews: bool = typer.Option(True, "--previews/--no-previews", help="Serve the Preview buttons (chapter and shot previews)"),
    from_render: Optional[str] = typer.Option(None, "--from-render", help="Take the score, chapter spans and loudness from this render instead of the newest"),
    score_wav: Optional[Path] = typer.Option(None, help="Use this score WAV (the whole film's) instead of the last render's"),
    ignore_lock: bool = typer.Option(False, "--ignore-lock", help="Plan previews without the manifest's plan lock"),
    poll: float = typer.Option(0.3, help="Poll interval in seconds"),
    debounce: float = typer.Option(0.6, help="A request must be unchanged this long before it is served"),
):
    """Serve the review page's requests from one process: the Preview buttons (chapter and shot previews at 540p) and the
    Pronunciation tab. One request at a time; stop with Ctrl-C or `movie-maker jobs stop`."""
    from src.core.jobs import register_run
    from src.core.manifest import ProjectManifest
    from src.director.pipeline import resolve_media_dir
    from src.editorial.watch import PreviewWatcher, ReviewWatcher
    from src.render import preview as PV
    from src.cli import _voice_sample

    d = project_dir(project)
    m = ProjectManifest.load(d)
    say = lambda msg: console.print(msg, markup=False, highlight=False)   # noqa: E731
    watchers = []
    if previews:
        PV.use_preview_codec()
        session = PV.PreviewSession(d, media_dir=resolve_media_dir(m, media_dir), voice_sample=_voice_sample(m), from_render=from_render,
                                    score_wav=score_wav, keep_lock=not ignore_lock, say=say)
        watchers.append(PreviewWatcher(d, PV.make_preview_renderer(session, say), poll_sec=poll, debounce_sec=debounce))
    if voice:
        from src.voice.pron_watch import PronWatcher, make_f5_renderer
        watchers.append(PronWatcher(d, make_f5_renderer(d), poll_sec=poll, debounce_sec=min(debounce, 0.4)))
    if not watchers:
        raise typer.BadParameter("nothing to serve: both --no-voice and --no-previews were given")
    for w in watchers:
        console.print(f"[bold green]watching[/] {w.requests_dir}")
    console.print("Ctrl-C to stop")
    try:
        with register_run("review-watch"):
            ReviewWatcher(watchers, poll_sec=poll).run()
    except KeyboardInterrupt:
        console.print("stopped")


@review_app.command("open")
def open_page(project: Path = typer.Option(..., help="Project directory, name or story.yaml")):
    """Open the review page in the default browser (use Chrome, Edge or Arc to be able to save into the folder)."""
    page = project_dir(project) / "review" / "index.html"
    if not page.exists():
        raise typer.BadParameter(f"{page} does not exist: run `movie-maker review export` first")
    subprocess.run(["open", str(page)] if sys.platform == "darwin" else ["xdg-open", str(page)])


@review_app.command("ingest")
def ingest_cmd(
    project: Path = typer.Option(..., help="Project directory, name or story.yaml"),
    file: Optional[Path] = typer.Option(None, help="decisions.json to merge (default: <project>/review/decisions.json)"),
    dry_run: bool = typer.Option(False, help="Show what would change without writing"),
    allow_reformat: bool = typer.Option(False, help="Let story.yaml edits rewrite a file that has comments or a non-canonical layout (a backup is kept)"),
):
    """Merge the page's decisions into the database, the pronunciation lexicon and (script, score, cards) story.yaml.

    Idempotent. Story edits are validated through the manifest, shown as a diff, backed up, and applied all or nothing.
    A finished setup (review/setup.json from the guided new project page) is applied to story.yaml first, the same as `movie-maker init --apply-setup`."""
    from src.editorial import setup as SU
    from src.editorial.ingest import ingest

    d = project_dir(project)
    setup_done = False
    if file is None and SU.pending_setup(d):
        try:
            srep = SU.apply_setup(d, dry_run=dry_run, allow_reformat=allow_reformat)
        except SU.SetupError as e:
            console.print(f"[red]{e}[/]", highlight=False)
            raise typer.Exit(1)
        console.print(srep.summary(), markup=False, highlight=False)
        setup_done = True
    try:
        rep = ingest(d, file, dry_run, allow_reformat)
    except FileNotFoundError:
        if not setup_done:
            raise
        console.print("no review/decisions.json yet: only the setup was applied", markup=False)
        return
    console.print(rep.summary(), markup=False, highlight=False)
    if rep.failed:
        raise typer.Exit(1)


@review_app.command("brief")
def brief_cmd(
    project: Path = typer.Option(..., help="Project directory, name or story.yaml"),
    as_json: bool = typer.Option(False, "--json", help="Print JSON instead of markdown"),
):
    """Print the human's decisions and notes as structured feedback, with the shot context."""
    from src.editorial.brief import brief_markdown, build_brief

    b = build_brief(project_dir(project))
    typer.echo(json.dumps(b, indent=1, ensure_ascii=False) if as_json else brief_markdown(b))


@review_app.command("ratings")
def ratings_cmd(
    project: Path = typer.Option(..., help="Project directory, name or story.yaml"),
    reread: bool = typer.Option(True, help="Re-read ratings from the originals' metadata first"),
    sidecars: bool = typer.Option(False, help="Write XMP sidecars to projects/<name>/sidecars/"),
    next_to_media: bool = typer.Option(False, help="OPT-IN: write sidecars beside the originals instead (never touches the originals themselves)"),
    only_decided: bool = typer.Option(True, help="Only assets with a review rating or a must/never decision"),
):
    """Read star ratings from EXIF/XMP and write XMP sidecars."""
    from src.editorial import ratings as RT
    from src.editorial.db import connect, db_path

    d = project_dir(project)
    conn = connect(db_path(d))
    try:
        if reread:
            console.print(f"file ratings read: {RT.read_ratings_into_db(conn) or 'none found'}")
        else:
            RT.refresh_human_stars(conn)
        n = conn.execute("SELECT COUNT(*) FROM assets WHERE human_stars IS NOT NULL").fetchone()[0]
        console.print(f"{n} asset(s) carry a human rating")
        if sidecars or next_to_media:
            rep = RT.write_sidecars(conn, d, next_to_media=next_to_media, only_decided=only_decided)
            console.print(f"sidecars: {len(rep['written'])} written, {len(rep['unchanged'])} unchanged, {len(rep['skipped_foreign'])} skipped (not ours)")
    finally:
        conn.close()


@review_app.command("status")
def status(project: Path = typer.Option(..., help="Project directory, name or story.yaml")):
    """Summarise the database."""
    from src.editorial.db import connect, current_run, db_path, current_version

    d = project_dir(project)
    conn = connect(db_path(d))
    try:
        run = current_run(conn)
        console.print(f"schema v{current_version(conn)}; runs: {[r[0] for r in conn.execute('SELECT run_id FROM runs')]}")
        for t in ("assets", "shots", "sentences", "dialogue_segments", "lexicon", "decisions", "comments"):
            console.print(f"  {t}: {conn.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]}")
        if run:
            console.print(f"current run {run['run_id']}: {run['shot_count']} shots, {run['duration_sec']:.1f}s, built {run['built_at']}")
    finally:
        conn.close()


@review_app.command("compare")
def compare_cmd(
    project: Path = typer.Option(..., help="Project directory, name or story.yaml"),
    a: Optional[str] = typer.Option(None, "--a", help="The older run: its id, label or the end of its id (default: the run before B)"),
    b: Optional[str] = typer.Option(None, "--b", help="The newer run (default: the current run)"),
    as_json: bool = typer.Option(False, "--json", help="Print the whole comparison as JSON"),
    limit: Optional[int] = typer.Option(None, help="Text output: show only the first N changes"),
):
    """Which shots were added, removed, moved or retrimmed between two runs, and why (where the data records a reason)."""
    from src.editorial import compare as CP
    from src.editorial.db import connect, current_run, db_path

    d = project_dir(project)
    conn = connect(db_path(d))
    try:
        try:
            b_id = CP.resolve_run(conn, b) if b else (current_run(conn) or {"run_id": None})["run_id"]
            if b_id is None:
                raise typer.BadParameter("the database has no run yet: run `movie-maker review build` first")
            a_id = CP.resolve_run(conn, a) if a else CP.previous_run_id(conn, b_id)
            if a_id is None:
                raise typer.BadParameter(f"{b_id} is the first run, so there is nothing before it to compare with; pass --a")
            diff = CP.compare_runs(conn, a_id, b_id)
        except KeyError as e:
            raise typer.BadParameter(str(e.args[0]))
    finally:
        conn.close()
    typer.echo(json.dumps(diff, indent=1, ensure_ascii=False) if as_json else CP.render_text(diff, limit))


@review_app.command("runs")
def runs_cmd(
    project: Path = typer.Option(..., help="Project directory, name or story.yaml"),
    rename: Optional[Tuple[str, str]] = typer.Option(None, "--rename", help='Give a run a new label: --rename RUN "v5.1 film" (RUN is an id, a version name or the end of an id)'),
    forget: Optional[str] = typer.Option(None, "--forget", help="Drop a run's rows from the edit database (never any file). Needs the exact run id or exact version name. Refused for the current run and for a run a decision names"),
    tidy: bool = typer.Option(False, "--tidy", help="Replace labels the program made up (the title, an iterate timestamp) with the clean version label; names you chose stay"),
    as_json: bool = typer.Option(False, "--json", help="Print the list as JSON"),
):
    """List the runs of the edit database as versions (films and plans, which is current, which are older), or rename or forget one.

    The page's Versions control shows exactly this list. Run `review export` afterwards to refresh the page."""
    from src.core.manifest import ProjectManifest
    from src.editorial import compare as CP
    from src.editorial import versions as VN
    from src.editorial.db import connect, db_path

    d = project_dir(project)
    try:
        title = ProjectManifest.load(d).title
    except Exception:
        title = None
    conn = connect(db_path(d))
    try:
        try:
            if rename:
                rid = CP.resolve_run(conn, rename[0])
                console.print(f"{rid}: label is now {VN.rename_run(conn, rid, rename[1])!r}", markup=False, highlight=False)
                why = VN.ignored_version_reason(rid, rename[1])
                if why:
                    typer.echo(f"note: the label is stored but does not change the version: {why}")
            if forget:
                rid = VN.resolve_exact(conn, forget, title)      # exact id or exact version name only
                row = conn.execute("SELECT kind, label FROM runs WHERE run_id=?", (rid,)).fetchone()
                console.print(f"{forget!r} is run {rid} ({VN.display_name(rid, row['kind'], row['label'], title)})", markup=False, highlight=False)
                VN.forget_run(conn, rid, d)
                console.print(f"{rid}: dropped from the edit database (no file was touched)", markup=False, highlight=False)
            if tidy:
                done = VN.tidy_labels(conn, title)
                for rid, old, new in done:
                    console.print(f"{rid}: {old!r} -> {new!r}", markup=False, highlight=False)
                console.print(f"{len(done)} label(s) tidied", markup=False)
        except KeyError as e:
            raise typer.BadParameter(str(e.args[0]))
        except VN.RunsError as e:
            console.print(f"refused: {e}", markup=False, highlight=False)
            raise typer.Exit(1)
        info = VN.describe(conn, title)
    finally:
        conn.close()
    if as_json:
        typer.echo(json.dumps(info, indent=1, ensure_ascii=False))
        return
    typer.echo(_runs_text(info, d.name))


def _runs_text(info: dict, project: str) -> str:
    runs, dflt = info["runs"], info["default"]
    names = {r["run_id"]: r["name"] for r in runs}
    multi = len(info.get("lineages", [])) > 1
    lines = [f"Versions of {project}: {len(runs)} run(s)" + (f", {len(info['lineages'])} cuts ({', '.join(info['lineages'])})" if multi else "") + (f"; the page opens on the {names[dflt['run']]}" if dflt else "")]

    def row(r):
        mark = [w for w, on in (("current film", r["current_film"]), ("latest plan", r["latest_plan"]), ("database's current run", r["db_current"])) if on]
        dur = int(round(r["duration"] or 0))
        what = ("the file you can watch" if r["file"] else "file missing") if r["kind"] == "film" else "not rendered yet"
        return (f"  {r['name']:<14} " + (f"[{r['lineage']}] " if multi else "") + f"{(r['created_at'] or '')[:10]}  {dur // 60}:{dur % 60:02d}  {what}" + (f"  [{', '.join(mark)}]" if mark else "")
                + f"\n      id {r['run_id']}" + (f"  (stored label {r['stored_label']!r})" if r["stored_label"] != r["name"] else ""))
    films = [r for r in runs if r["kind"] == "film"]
    live = [r for r in runs if r["kind"] == "plan" and not r["superseded"]]
    old = [r for r in runs if r["kind"] == "plan" and r["superseded"]]
    for title, group in (("Films (rendered)", films), ("Plans (not rendered)", live)):
        lines += ["", title] + ([row(r) for r in group] or ["  none"])
    if old:
        lines += ["", "Older plans (folded away in the page)"] + [row(r) + f"\n      older because {r['superseded_why']}" for r in old]
    return "\n".join(lines)


@review_app.command("cards")
def cards_cmd(project: Path = typer.Option(..., help="Project directory, name or story.yaml"),
              pending: bool = typer.Option(True, help="Include the edits saved in review/decisions.json that story.yaml does not hold yet")):
    """Render every on-screen card with the film's own typography into review/cards/ (a real preview of pending edits)."""
    import json as _json

    from src.editorial import storyview as SV
    from src.editorial.db import connect, current_run, db_path

    d = project_dir(project)
    eff = {}
    dj = d / "review" / "decisions.json"
    if pending and dj.exists():
        eff = {p: e["value"] for p, e in (_json.loads(dj.read_text()).get("edits") or {}).items()}
    bgs = {}
    conn = connect(db_path(d))
    try:
        run = current_run(conn)
        if run:
            for r in conn.execute("SELECT group_id, clip_id FROM shots WHERE run_id=? ORDER BY ord", (run["run_id"],)):
                if r["group_id"] not in bgs:
                    t = next(iter((d / "review" / "media" / "thumbs").glob(f"{r['clip_id']}-*.jpg")), None)
                    if t:
                        bgs[r["group_id"]] = str(t)
    finally:
        conn.close()
    made = SV.render_card_previews(d, d / "review" / "cards", bgs, eff, say=console.print)
    console.print(f"{len(made)} card(s) rendered in {d / 'review' / 'cards'}" + (f" (with {len(eff)} pending edit(s))" if eff else ""))


@review_app.command("notes")
def notes_cmd(
    project: Path = typer.Option(..., help="Project directory, name or story.yaml"),
    as_json: bool = typer.Option(False, "--json", help="Print the bundle as JSON instead of a summary"),
):
    """Every note with what it is attached to (shot, chapter, film) and, for shot notes, the candidates the agent may propose.

    Writes review/notes_bundle.json. The agent turns the notes into review/proposals.json (see `review proposals`); nothing changes the cut until the owner accepts a proposal in the page."""
    from src.editorial import notes as NT

    d = project_dir(project)
    path, bundle = NT.write_bundle(d)
    typer.echo(json.dumps(bundle, indent=1, ensure_ascii=False) if as_json else NT.bundle_markdown(bundle) + f"written: {path}")


proposals_app = typer.Typer(name="proposals", help="Notes turned into proposed edits the owner accepts or rejects in the page.")
review_app.add_typer(proposals_app, name="proposals")


@proposals_app.command("draft")
def proposals_draft(
    project: Path = typer.Option(..., help="Project directory, name or story.yaml"),
    dry_run: bool = typer.Option(False, help="Print what would be written without writing review/proposals.json"),
):
    """Write review/proposals.json from the built-in rules (too long, use the other shot, blurry, keep, stars).

    Proposals an agent wrote (source not starting with rule:) are kept. Notes no rule can parse are listed as needing the agent."""
    from src.editorial import proposals as PR

    d = project_dir(project)
    doc, _ = PR.draft_file(d)
    n_rule = sum(1 for p in doc["proposals"] if str(p.get("source", "")).startswith(PR.RULE_PREFIX))
    for p in doc["proposals"]:
        console.print(f"{p['id']} {p['kind']} (confidence {p['confidence']}, {', '.join(p['notes'])}): {p['rationale']}", highlight=False, markup=False)
    for x in doc["needs_agent"]:
        console.print(f"needs the agent {x['note']}: \"{x['text']}\" ({x['why']})", highlight=False, markup=False)
    if dry_run:
        console.print(f"{n_rule} rule proposal(s), {len(doc['needs_agent'])} need the agent (dry run, nothing written)", highlight=False, markup=False)
        return
    path = PR.write_proposals(d, doc)
    rep, n = PR.validate_file(d)
    console.print(f"{n_rule} rule proposal(s), {len(doc['proposals']) - n_rule} kept from the agent, {len(doc['needs_agent'])} need the agent -> {path}", highlight=False, markup=False)
    if not rep.ok or rep.warnings:
        console.print(rep.text(n), highlight=False, markup=False)


@proposals_app.command("validate")
def proposals_validate(
    project: Path = typer.Option(..., help="Project directory, name or story.yaml"),
    file: Optional[Path] = typer.Option(None, help="Proposals file (default: <project>/review/proposals.json)"),
):
    """Check a proposals file against the schema and the project: assets exist, trims fall inside the source, swaps go to library assets.

    Exit code 1 when there are errors. Run it before handing proposals to the owner."""
    from src.editorial import proposals as PR

    rep, n = PR.validate_file(project_dir(project), file)
    console.print(rep.text(n), highlight=False, markup=False)
    if not rep.ok:
        raise typer.Exit(1)
