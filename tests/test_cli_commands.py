"""Every top-level function in src/cli.py that takes typer options is a registered command (a lost @app.command()
decorator once left `captions` unreachable after a merge)."""

import inspect

import typer

from src import cli


def test_every_command_function_is_registered():
    registered = {c.callback.__name__ for c in cli.app.registered_commands}
    candidates = {name for name, fn in inspect.getmembers(cli, inspect.isfunction)
                  if fn.__module__ == cli.__name__ and not name.startswith("_")
                  and any(isinstance(p.default, typer.models.OptionInfo) for p in inspect.signature(fn).parameters.values())}
    assert candidates - registered == set()


def test_help_lists_the_commands():
    from typer.testing import CliRunner
    out = CliRunner().invoke(cli.app, ["--help"]).output
    for name in ("render", "doctor", "captions", "metadata", "jobs", "review", "voice"):
        assert name in out
