"""``movie-maker voice ...`` commands: pronunciation lexicon, the review-page watcher, voice auditions."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

voice_app = typer.Typer(name="voice", help="Narration voice: pronunciation lexicon, review-page watcher, auditions.")
console = Console()


def _project_dir(project: Path) -> Path:
    from src.core.config import WORKSPACE_ROOT

    p = Path(project)
    for cand in (p, WORKSPACE_ROOT / p, WORKSPACE_ROOT / "projects" / str(project)):
        if cand.exists():
            return cand.parent if cand.is_file() else cand
    raise typer.BadParameter(f"project not found: {project}")


@voice_app.command("lexicon-scan")
def lexicon_scan(
    project: Path = typer.Option(..., help="Project directory, name or story.yaml"),
    prerender: bool = typer.Option(True, help="Pre-render audio for each flagged word (needs the F5 model)"),
    refresh: bool = typer.Option(False, help="Re-derive unreviewed auto entries with the current engine"),
    wiktionary: bool = typer.Option(True, help="Use Wiktionary IPA when online (cached; offline falls back to espeak-ng)"),
):
    """Scan every narration script for foreign words, add needs_review lexicon entries, pre-render their audio."""
    from src.core.config import CACHE_DIR
    from src.voice.lexicon import Lexicon
    from src.voice.phonetics import WiktionaryIPA
    from src.voice.scan import prerender as do_prerender, scan_project

    d = _project_dir(project)
    wik = WiktionaryIPA(CACHE_DIR / "wiktionary_ipa.json", enabled=wiktionary)
    res = scan_project(d, wiktionary=wik, refresh=refresh)
    lex = Lexicon.load(d)
    table = Table(title=f"Pronunciation candidates ({len(res.candidates)}); lexicon has {len(lex)} entries")
    for col in ("Word", "Lang", "Uses", "IPA", "Respelling", "Alternatives", "Why"):
        table.add_column(col)
    for c in res.candidates:
        e = lex.get(c.word)
        table.add_row(c.word, e.language if e else c.language_guess, str(c.occurrences), (e.ipa if e else ""),
                      (e.respelling if e else ""), " | ".join(e.alternatives) if e else "", c.reason)
    console.print(table)
    console.print(f"saved {lex.path}")
    if prerender:
        from src.voice.pron_watch import make_f5_renderer

        n = do_prerender(d, lex, make_f5_renderer(d))
        console.print(f"pre-rendered {n} audio files in {d / 'review' / 'pron_audio'}")


@voice_app.command("pron-watch")
def pron_watch(
    project: Path = typer.Option(..., help="Project directory, name or story.yaml"),
    poll: float = typer.Option(0.3, help="Poll interval in seconds"),
    debounce: float = typer.Option(0.4, help="A request must be unchanged this long before it is rendered"),
):
    """Serve the review page's Pronunciation tab: render requested words in the cloned voice (keeps F5 warm)."""
    from src.voice.pron_watch import PronWatcher, make_f5_renderer

    d = _project_dir(project)
    w = PronWatcher(d, make_f5_renderer(d), poll_sec=poll, debounce_sec=debounce)
    console.print(f"[bold green]watching[/] {w.requests_dir}  (Ctrl-C to stop)")
    try:
        w.run()
    except KeyboardInterrupt:
        console.print("stopped")


@voice_app.command("lexicon-derive")
def lexicon_derive(
    word: str = typer.Argument(..., help="Word or phrase"),
    language: str = typer.Option("pt-pt", help="Language code, e.g. pt-pt, pt-br, es, fr, it, de"),
):
    """Show the IPA and respelling alternatives for one word (no files written)."""
    from src.voice.lexicon import Lexicon

    e = Lexicon().derive(word, language)
    console.print(f"{e.word}  [{e.language}]  IPA {e.ipa or '-'}  ({e.source or 'none'})")
    for r in [e.respelling] + e.alternatives:
        console.print(f"  {r}")


@voice_app.command("audition")
def audition(
    out: Path = typer.Option(Path("data/outputs/voice_audition_v6.wav"), help="Audition wav to write"),
    project: Path = typer.Option(Path("sample_trip"), help="Project whose scripts supply the sentences"),
    round2: bool = typer.Option(False, "--round2", help="Round 2: raw references, post chain, Chatterbox and MOSS-TTS-Nano"),
    reference: Optional[Path] = typer.Option(None, help="Round 2: a new reference recording (file in the voice sample dir or a path)"),
    ref_start: Optional[float] = typer.Option(None, help="Round 2: stretch start in seconds (default: best by quality score)"),
    ref_end: Optional[float] = typer.Option(None, help="Round 2: stretch end in seconds"),
    skip_external: bool = typer.Option(False, help="Round 2: skip MOSS-TTS-Nano"),
    round3: bool = typer.Option(False, "--round3", help="Round 3: one identical sentence, faster, young levers, MOSS tuning (needs --reference)"),
):
    """Render the V3 voice audition. Round 1: labelled F5 presets. Round 2 (--round2):."""
    from src.core.config import VOICE_SAMPLE_DIR
    from src.voice.audition import run_audition, run_round2

    if round3:
        if reference is None:
            raise typer.BadParameter("--round3 needs --reference <new recording>")
        ref = Path(reference) if Path(reference).exists() else Path(VOICE_SAMPLE_DIR) / reference
        from src.voice.audition import run_round3

        for line in run_round3(_project_dir(project), out, ref):
            console.print(line)
        return
    if round2:
        ref = Path(reference) if reference else None
        if ref is not None and not ref.exists():
            ref = Path(VOICE_SAMPLE_DIR) / ref
        for line in run_round2(_project_dir(project), out, ref, ref_start, ref_end, skip_external=skip_external):
            console.print(line)
        return
    for line in run_audition(_project_dir(project), out):
        console.print(line)

@voice_app.command("pick-reference")
def pick_reference(
    file: Path = typer.Argument(..., help="Recording (file in the voice sample dir or a path)"),
    top: int = typer.Option(6, help="How many stretches to list"),
):
    """Rank 8 to 15 s stretches of a recording by SNR, clipping, fluency, transcript confidence, brightness and boundaries."""
    from src.core.config import VOICE_SAMPLE_DIR
    from src.voice.reference import rank_stretches

    f = file if file.exists() else Path(VOICE_SAMPLE_DIR) / file
    table = Table(title=f"Reference stretches in {f.name}")
    for col in ("Score", "Start", "End", "wpm", "SNR dB", "Conf", "HF %", "Bound", "Text"):
        table.add_column(col)
    for s in rank_stretches(f, top=top):
        table.add_row(str(s.score), f"{s.start:.2f}", f"{s.end:.2f}", f"{s.wpm:.0f}", f"{s.snr_db:.1f}", f"{s.confidence:.2f}",
                      f"{s.hf_pct:.1f}", f"{s.boundary:.1f}", s.text[:60])
    console.print(table)
    console.print("Use in the manifest:  voice: {reference: <file>, ref_start: <start>, ref_end: <end>}")
