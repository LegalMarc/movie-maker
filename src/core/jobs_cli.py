"""``movie-maker jobs ...``: what is running, what holds the heavy-model slots, and a safe way to stop a run."""

from __future__ import annotations

from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

jobs_app = typer.Typer(name="jobs", help="Active runs, held job slots (ace, f5, whisper, ffmpeg, captioner) and safe stop.")
console = Console()


@jobs_app.command("list")
def list_cmd():
    """Show active runs and the leases that hold memory or exclusive slots."""
    from src.core import jobs as J

    runs = J.list_runs()
    t = Table(title=f"Active runs ({len(runs)})")
    for col in ("Run id", "Name", "Pid", "Pgid", "Age", "Command"):
        t.add_column(col, overflow="fold")
    for r in runs:
        t.add_row(r["run_id"], r.get("name", ""), str(r["pid"]), str(r["pgid"]), J._age(r.get("started_ts")), r.get("command", ""))
    console.print(t)

    leases = J.list_leases()
    u = J.usage()
    t = Table(title=f"Held job slots ({len(leases)}): memory {u['memory_gb']:g} of {u['memory_budget_gb']:g} GB, "
                    f"CPU slots {u['cpu_slots']} of {u['cpu_budget']}")
    for col in ("Job", "Excl", "GB", "CPU", "Pid", "Run", "Age", "What"):
        t.add_column(col, overflow="fold")
    for x in leases:
        t.add_row(x["kind"], "yes" if x.get("exclusive") else "", f"{x.get('memory_gb', 0):g}", str(x.get("cpu_slots", 0)),
                  str(x["pid"]), x.get("run_id") or "", J._age(x.get("started_ts")), x.get("description", ""))
    console.print(t)


@jobs_app.command("stop")
def stop_cmd(
    run_id: str = typer.Argument(..., help="Run id from `movie-maker jobs list` (a unique prefix works)"),
    grace: Optional[float] = typer.Option(None, help="Seconds between SIGTERM and SIGKILL (default 30)"),
):
    """Stop one run: SIGTERM to its process group only, SIGKILL after the grace period. Never use pkill or killall."""
    from src.core import jobs as J

    try:
        console.print(J.stop_run(run_id, grace=J.STOP_GRACE_SEC if grace is None else grace))
    except J.StopRefused as e:
        console.print(f"[bold red]refused:[/] {e}")
        raise typer.Exit(1)
