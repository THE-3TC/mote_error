"""Run the docs' (and the README's) code and check its printed output.

Each page's ```python blocks run in order, in one namespace, in a temporary
folder. Where a ```text block follows one, the block's printed output must
match it. ```bash blocks of ``mote-error`` commands run the same way, in the
same folder (other ```bash blocks, such as ``pip install``, do not). Blocks fenced ```py or ```sh need things the tests do not have (a
model, your own folders) and are not run.
"""

import contextlib
import io
import re
import shlex
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")

DOCS = Path(__file__).resolve().parents[1] / "docs"
BLOCK = re.compile(r"^```(\w+)[^\n]*\n(.*?)^```", re.S | re.M)
README = DOCS.parent / "README.md"
PAGES = sorted(p for p in DOCS.rglob("*.md")
               if "```python" in p.read_text(encoding="utf-8") or "```bash\nmote-error" in p.read_text(encoding="utf-8"))
PAGES.append(README)  # its quick start too


def _blocks(page: Path):
    """(language, code, expected output or None) for each ```python and ```bash block."""
    found = [(m.group(1), m.group(2)) for m in BLOCK.finditer(page.read_text(encoding="utf-8"))]
    for k, (lang, body) in enumerate(found):
        if lang == "python" or (lang == "bash" and body.startswith("mote-error ")):
            nxt = found[k + 1] if k + 1 < len(found) else None
            yield lang, body, (nxt[1] if nxt and nxt[0] == "text" else None)


def _run_commands(code: str) -> None:
    from mote_error.cli import main

    for line in code.strip().splitlines():
        args = shlex.split(line)
        assert args[0] == "mote-error", f"a mote-error ```bash block holds other commands: {line!r}"
        main(args[1:])


def _norm(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.strip().splitlines())


@pytest.mark.parametrize("page", PAGES, ids=[p.name if p == README else str(p.relative_to(DOCS)) for p in PAGES])
def test_page_code_runs_and_prints_what_it_says(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    namespace: dict = {}
    for lang, code, expected in _blocks(page):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            if lang == "bash":
                _run_commands(code)
            else:
                exec(compile(code, str(page), "exec"), namespace)
        if expected is not None:
            assert _norm(out.getvalue()) == _norm(expected), f"in {page.name}:\n{code}"
