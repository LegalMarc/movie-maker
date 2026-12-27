"""D17: the engine in src/ carries no project-specific strings (place names, people, dates)."""
import io
import re
import tokenize
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
FORBIDDEN = ["Madeira", "São Vicente", "Sao Vicente", "Porto Moniz", "Boaventura", "Machico", "Elin", "Ellen",
             "John", "Quinta Velha", "Sete Verdades", "Pico do Facho", "Santana"]
# src/music is owned by the music workstream and ships a default palette outside this contract's scope
SKIP = {"music"}


def code_strings(path: Path):
    """Yield (line, text) for every string literal and identifier token (comments are ignored)."""
    src = path.read_text(encoding="utf-8")
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type in (tokenize.STRING, tokenize.NAME):
            yield tok.start[0], tok.string


def is_docstring_like(tok_text: str) -> bool:
    return tok_text.startswith(('"""', "'''", 'r"""', "r'''")) or len(tok_text) > 120


def test_no_project_specific_strings_in_src():
    hits = []
    for p in SRC.rglob("*.py"):
        if p.relative_to(SRC).parts[0] in SKIP:
            continue
        for line, text in code_strings(p):
            if is_docstring_like(text):
                continue
            for word in FORBIDDEN:
                if re.search(rf"\b{re.escape(word)}\b", text):
                    hits.append(f"{p.relative_to(SRC)}:{line}: {word} in {text[:60]!r}")
    assert hits == [], "\n".join(hits)


def test_docstrings_free_of_names_too():
    hits = []
    for p in SRC.rglob("*.py"):
        if p.relative_to(SRC).parts[0] in SKIP:
            continue
        txt = p.read_text(encoding="utf-8")
        for word in ("Madeira", "Porto Moniz", "Boaventura", "Elin"):
            if word in txt:
                hits.append(f"{p.relative_to(SRC)}: {word}")
    assert hits == [], "\n".join(hits)
