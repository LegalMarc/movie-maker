"""``movie-maker iterate``: one command for a review round (roadmap item Q1).

A round used to be several commands run by hand: ``review ingest``, a dry-run re-plan, ``render``, the master validator,
``review build`` and ``review export``. This runs them in order as stages of ONE checkpointed run (``src/render/checkpoint.py``):

    ingest       merge review/decisions.json into the edit database, the lexicon and story.yaml
    replan       dry-run plan (no synthesis, no models): the plan storyboard and the planner's notes
    prepare plan score snap picture audio encode      the render's own stages (``RENDER_STAGES``, ``run_render``)
    qa           the QA hooks (``QA_HOOKS``): the film QA (src/qa/film_qa.py), reusing the report the render wrote
    page_build   ``review build`` from the new storyboard and render JSON
    page_export  ``review export``: thumbnails, proxies, snapshot and the page

``--plan-only`` runs ``ingest``, ``replan``, ``page_build`` and ``page_export`` (the page is built from the plan, nothing is
rendered). Agents run that before the owner has seen a plan; a full iterate renders and is the owner's call.

One run, one stage list, rather than a parent run that delegates ``render`` to a child run: ``run_render`` already takes the
checkpoint of the surrounding scope, so the render stages sit in the same ``state.json`` and the same ``--resume`` pointer.
There is a single run id (it is also the one in ``render.json``), one status file and one set of durations for the ETA, and
an interrupted iterate resumes at the stage it stopped in with the fingerprint rules of ``src/render/checkpoint.py``.
The cost is that a render started alone and an iterate share a stage vocabulary, so a resume only continues a run of its own
command (``state["command"]``).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

from src.core.config import OUTPUT_DIR
from src.core.manifest import ProjectManifest
from src.render import render_run as RR
from src.render.checkpoint import current_checkpoint, file_identity, media_listing_fingerprint, project_inputs

ITERATE_HEAD = ["ingest", "replan"]
ITERATE_TAIL = ["qa", "page_build", "page_export"]
PLAN_ONLY_STAGES = ["ingest", "replan", "page_build", "page_export"]
SPEC_FILE = "validation_spec.json"
VALIDATE_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "validate_master.py"


def iterate_stages(plan_only: bool, manifest=None) -> List[str]:
    """The stage names of an iterate run in order (with the HDR render stages when ``manifest`` has an HDR output)."""
    return list(PLAN_ONLY_STAGES) if plan_only else ITERATE_HEAD + RR.render_stages(manifest) + ITERATE_TAIL


class IterateError(RuntimeError):
    """A step failed in a way that makes the rest of the round pointless (an invalid story edit, a missing master)."""


# -------------------------------------------------------------------------------------------------- QA hooks

@dataclass
class QAContext:
    project_dir: Path
    master: Path
    spec: Optional[Path]
    out_dir: Path
    run_id: str = ""
    say: Callable[[str], None] = print


#: name -> hook(ctx) -> {"passed": bool, "summary": str, "report": optional path}. The film QA module (src/qa/film_qa.py)
#: registers itself here with ``register_qa_hook`` and takes its place in ``QA_ORDER``.
QA_HOOKS: Dict[str, Callable[[QAContext], dict]] = {}
QA_ORDER: List[str] = []


def register_qa_hook(name: str, fn: Callable[[QAContext], dict], position: Optional[int] = None) -> None:
    """Add (or replace) a QA hook. A new name joins ``QA_ORDER`` (at ``position``, default the end)."""
    QA_HOOKS[name] = fn
    if name not in QA_ORDER:
        QA_ORDER.insert(len(QA_ORDER) if position is None else position, name)


def validate_master_hook(ctx: QAContext) -> dict:
    """``scripts/validate_master.py`` with the project's ``validation_spec.json``. A failed check is a result, not an
    exception: the review page must still be rebuilt so the owner sees what failed."""
    ctx.out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(VALIDATE_SCRIPT), str(ctx.master), "--out-dir", str(ctx.out_dir),
           "--json", str(ctx.out_dir / "validate_master.json"), "--md", str(ctx.out_dir / "validate_master.md")]
    if ctx.spec is not None:
        cmd += ["--spec", str(ctx.spec)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    rep_path = ctx.out_dir / "validate_master.json"
    if r.returncode not in (0, 1) or not rep_path.exists():
        return {"passed": False, "summary": f"validator did not run (exit {r.returncode}): {(r.stderr or r.stdout).strip()[-200:]}", "report": None}
    rep = json.loads(rep_path.read_text())
    failed = [c.get("name") for c in rep.get("checks", []) if not c.get("pass")]
    return {"passed": bool(rep.get("pass")), "report": str(ctx.out_dir / "validate_master.md"),
            "summary": "all checks pass" if rep.get("pass") else "failed: " + ", ".join(str(f) for f in failed)}


def film_qa_hook(ctx: QAContext) -> dict:
    """The film QA (``src/qa/film_qa.py``). The render already ran it as its last stage and wrote ``<stem>.qa.json``
    beside the master; that report is used when it is newer than the master, so a round never pays for QA twice.
    The film QA includes the generic validator's rows, so ``validate_master`` is not registered by default."""
    from src.qa.film_qa import load_render, load_spec, load_storyboard, run_qa, write_report
    from src.core.manifest import ProjectManifest

    master = Path(ctx.master)
    rep_path = master.with_name(master.stem + ".qa.json")
    if rep_path.is_file() and rep_path.stat().st_mtime >= master.stat().st_mtime:
        rep = json.loads(rep_path.read_text())
    else:
        manifest = ProjectManifest.load(ctx.project_dir)
        report = run_qa(master, load_storyboard(master, None), render=load_render(master), spec=load_spec(manifest),
                        manifest=manifest, say=ctx.say)
        rep_path = write_report(report, master)
        rep = report.as_dict()
    counts = rep.get("counts") or {}
    failed = [r.get("name") for r in rep.get("checks", []) if r.get("status") == "FAIL"]
    return {"passed": not failed and rep.get("status") != "FAIL", "report": str(rep_path),
            "summary": (f"{counts.get('PASS', 0)} pass, {counts.get('WARN', 0)} warn" if not failed
                        else "failed: " + ", ".join(str(f) for f in failed))}


register_qa_hook("film_qa", film_qa_hook)


# -------------------------------------------------------------------------------------------------- the steps
# Each step is a module-level function so a test can replace it without touching a model, ffmpeg or media.

def decisions_sha(project_dir: Path) -> Optional[str]:
    p = Path(project_dir) / "review" / "decisions.json"
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def last_ingested_sha(project_dir: Path) -> Optional[str]:
    """sha256 of the decisions file the newest history row says was ingested last, None when the newest entry is not an
    ingest (a different file was ingested since) or there is no database."""
    from src.editorial.db import connect, db_path
    p = db_path(Path(project_dir))
    if not Path(p).exists():
        return None
    conn = connect(p)
    try:
        row = conn.execute("SELECT sha256, source FROM decisions_history ORDER BY id DESC LIMIT 1").fetchone()
    finally:
        conn.close()
    return row["sha256"] if row and row["source"] == "ingest" else None


def step_ingest(project_dir: Path, say: Callable[[str], None]) -> dict:
    """``review ingest``, skipped when decisions.json is the file the last ingest merged. Returns the stage data;
    ``data["skipped"]`` is the reason when it did nothing."""
    sha = decisions_sha(project_dir)
    if sha is None:
        from src.editorial.setup import pending_setup
        if pending_setup(project_dir):
            say(f"warning: review/setup.json is saved but not applied to story.yaml: run `movie-maker init --apply-setup --out {Path(project_dir) / 'story.yaml'}` first")
        return {"skipped": "no review/decisions.json yet (nothing was saved from the page)"}
    if last_ingested_sha(project_dir) == sha:
        return {"skipped": f"decisions.json unchanged since the last ingest (sha {sha[:8]})", "sha": sha}
    from src.editorial.ingest import ingest
    rep = ingest(project_dir)
    say(rep.summary())
    if rep.failed:
        raise IterateError("ingest failed: " + rep.summary().splitlines()[0] + " (story.yaml edits invalid; fix them in the page and run again)")
    return {"sha": sha, "changes": rep.total}


def plan_paths(manifest: ProjectManifest, output_filename: str) -> Dict[str, Path]:
    stem = Path(output_filename).stem
    plan = Path(OUTPUT_DIR) / f"{stem}_plan.storyboard.json"
    return {"stem": stem, "plan_storyboard": plan, "plan_notes": Path(str(plan).replace(".storyboard.json", "") + ".notes.json"),
            "storyboard": Path(OUTPUT_DIR) / f"{stem}.storyboard.json", "render_json": Path(OUTPUT_DIR) / f"{stem}.render.json"}


def step_replan(manifest: ProjectManifest, media_dir: Path, paths: Dict[str, Path], voice_sample, keep_lock: bool, say) -> dict:
    """The dry-run plan (no synthesis: narration timings come from the cache). Writes the plan storyboard and its notes."""
    from src.director.dry_run import plan_dry_run
    res = plan_dry_run(manifest, paths["plan_storyboard"], lineage=[paths["stem"]], keep_lock=keep_lock, media_dir=media_dir,
                       voice_sample=voice_sample)
    say(res.summary())
    return {"duration_sec": round(res.duration_sec, 1), "target_sec": round(res.target_sec, 1), "shots": res.shots}


def step_render(manifest: ProjectManifest, media_dir: Path, output_filename: str, voice_sample, console, **kw) -> dict:
    """The checkpointed render: its stages are stages of this run, so each is reused or re-run by its own fingerprint."""
    return RR.run_render(manifest, media_dir, output_filename, voice_sample=voice_sample, console=console, **kw)


def step_qa(project_dir: Path, master: Path, out_dir: Path, run_id: str, say: Callable[[str], None],
            hooks: Optional[Iterable[str]] = None) -> dict:
    """Run the registered QA hooks over the master. A hook that raises is recorded as failed, never fatal."""
    spec = Path(project_dir) / SPEC_FILE
    ctx = QAContext(Path(project_dir), Path(master), spec if spec.is_file() else None, Path(out_dir), run_id, say)
    results: Dict[str, dict] = {}
    for name in (list(hooks) if hooks is not None else list(QA_ORDER)):
        try:
            res = QA_HOOKS[name](ctx)
        except Exception as e:  # noqa: BLE001  a QA tool crash is a QA finding, the round still has to reach the page
            res = {"passed": False, "summary": f"{type(e).__name__}: {e}"[:300], "report": None}
        results[name] = res
        say(f"qa {name}: {'pass' if res.get('passed') else 'FAIL'} ({res.get('summary', '')})")
    return {"passed": all(r.get("passed") for r in results.values()), "hooks": results}


def step_page_build(project_dir: Path, storyboard: Path, render_json: Optional[Path], label: Optional[str], asr: bool, say) -> dict:
    from src.editorial.build import build_project
    rep = build_project(project_dir, storyboard=storyboard, render=render_json, label=label, asr=asr, say=say)
    for w in rep.warnings:
        say(f"warning: {w}")
    return {"run_id": rep.run_id, "shots": rep.shots, "warnings": len(rep.warnings), "built_ts": time.time()}   # built_ts: a rebuild always changes the digest, so the export after it re-runs


def step_page_export(project_dir: Path, say, measure: bool = True) -> dict:
    """``review export``. ``measure`` false (a plan-only round, which renders nothing) leaves the Grade tab to the C1 measurements already cached:
    measuring every unmeasured shot is minutes of 4K decodes, and the page says "not measured yet" for the ones it lacks."""
    from src.editorial.export import export_review
    out = export_review(project_dir, grade=True, grade_measure=measure, say=say)   # the Grade tab reads the measurements the render just cached
    return {"page": str(out)}


# -------------------------------------------------------------------------------------------------- the run

def _ident(path: Optional[Path]) -> Optional[dict]:
    return file_identity(path) if path and Path(path).is_file() else None


def _sha(path: Optional[Path]) -> Optional[str]:
    """Content hash of a small file (the storyboard and render JSON are rewritten by every render, so their mtime says nothing)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16] if path and Path(path).is_file() else None


def reload_manifest(manifest: ProjectManifest) -> ProjectManifest:
    """The manifest again from story.yaml: the ingest step may have written script, score or card edits into it."""
    return ProjectManifest.load(Path(manifest.root))


def run_iterate(manifest: ProjectManifest, media_dir: Path, output_filename: str, voice_sample: Optional[Path] = None,
                plan_only: bool = False, skip_music: bool = False, cue_sheet: bool = False, score_wav: Optional[Path] = None,
                allow_fallbacks: Iterable[str] = (), keep_lock: bool = False, asr: bool = True, console=None, allow_qa_fail: bool = False,
                allow_low_disk: bool = False) -> dict:
    """One review round as stages of the checkpoint run in scope (``checkpoint_scope(..., command="iterate")``).

    Returns ``{"run_id", "plan_only", "steps": [{"stage", "action": "ran" | "skipped", "reason"}], "plan", "render", "qa",
    "page", "output"}``."""
    def say(msg: str) -> None:
        if console is not None:
            console.print(msg)

    ckpt = current_checkpoint()
    ckpt.attach_say(say)
    project_dir = Path(manifest.root)
    stages = iterate_stages(plan_only, manifest)
    paths = plan_paths(manifest, output_filename)
    ckpt.declare(stages, options={"command": "iterate", "plan_only": plan_only, "output_filename": output_filename,
                                  "keep_lock": keep_lock, "asr": asr})
    code = ckpt.code_version()
    steps: List[dict] = []

    def run_stage(name: str, fingerprint: dict, body: Callable[[], dict], files: Callable[[dict], list] = lambda d: []) -> dict:
        """One iterate stage: reused when its fingerprint and outputs match (the checkpoint says why when resuming), else
        ``body()`` runs. A body that returns ``{"skipped": reason}`` did nothing and says why."""
        say(f"iterate: [{stages.index(name) + 1}/{len(stages)}] {name}")
        with ckpt.stage(name, fingerprint) as st:
            if st.reused:
                data, action, reason = st.data, "skipped", st.reason
            else:
                data = body()
                st.complete(data=data, files=files(data))
                action, reason = ("skipped", str(data["skipped"])) if data.get("skipped") else ("ran", "")
                say(f"iterate: {name}: " + (f"skipped, {reason}" if action == "skipped" else "ran"))
        steps.append({"stage": name, "action": action, "reason": reason})
        return data

    ing = run_stage("ingest", {"decisions": decisions_sha(project_dir)}, lambda: step_ingest(project_dir, say))
    if ing.get("changes"):
        manifest = reload_manifest(manifest)          # story.yaml was edited by the ingest: plan and render from the new text

    inputs = {**project_inputs(manifest, voice_sample), "media": media_listing_fingerprint(media_dir), "code": code}
    inputs.pop("mood", None)   # chapter moods only change the picture, which run_render fingerprints itself
    inputs.pop("correction", None)   # so do the correction setting and manual grades (C1)
    inputs.pop("outputs", None)      # and the HDR output (O2)
    plan_info = run_stage("replan", {**inputs, "keep_lock": keep_lock, "output_filename": output_filename},
                          lambda: step_replan(manifest, media_dir, paths, voice_sample, keep_lock, say),
                          lambda d: [paths["plan_storyboard"], paths["plan_notes"]])

    result: dict = {}
    qa: dict = {}
    if plan_only:
        sb_path, rj_path, label = paths["plan_storyboard"], None, None   # no label: the page build names the run from its stem ("v6.1 plan"), never the iterate timestamp
    else:
        say(f"iterate: [{stages.index('prepare') + 1}/{len(stages)}] render stages: " + ", ".join(RR.render_stages(manifest)))
        result = step_render(manifest, media_dir, output_filename, voice_sample, console, skip_music=skip_music, cue_sheet=cue_sheet,
                             score_wav=score_wav, allow_fallbacks=allow_fallbacks, allow_qa_fail=allow_qa_fail,
                             allow_low_disk=allow_low_disk)
        reasons = {e["stage"]: e["reason"] for e in ckpt.events}          # kept when this is a resume
        for rec in ckpt.state["stages"]:
            if rec["name"] in RR.render_stages(manifest):
                steps.append({"stage": rec["name"], "action": "skipped" if rec.get("reused") else "ran",
                              "reason": reasons.get(rec["name"], "reused") if rec.get("reused") else ""})
        master = Path(result["output"])
        spec = project_dir / SPEC_FILE
        qa = run_stage("qa", {"encode": ckpt.digest("encode"), "spec": _ident(spec), "hooks": list(QA_ORDER), "code": code},
                       lambda: step_qa(project_dir, master, ckpt.dir / "qa", ckpt.run_id, say),
                       lambda d: [r["report"] for r in d["hooks"].values() if r.get("report")])
        sb_path, rj_path, label = paths["storyboard"], paths["render_json"], None

    run_stage("page_build", {"storyboard": _sha(sb_path), "encode": ckpt.digest("encode") if not plan_only else None,
                                 "ingest": ckpt.digest("ingest"), "asr": asr, "label": label, "code": code},
              lambda: step_page_build(project_dir, sb_path, rj_path, label, asr, say))
    review = project_dir / "review"
    page = run_stage("page_export", {"build": ckpt.digest("page_build"), "ingest": ckpt.digest("ingest"), "measure": not plan_only, "code": code},
                     lambda: step_page_export(project_dir, say, measure=not plan_only),
                     lambda d: [review / "index.html", review / "snapshot.js"])
    return {"run_id": ckpt.run_id, "plan_only": plan_only, "steps": steps, "plan": plan_info, "render": result or None,
            "qa": qa or None, "page": page.get("page"), "output": result.get("output") if result else None}
