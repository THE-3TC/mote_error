"""The ``mote-error`` command: score folders of PAGE, ALTO, METS, DocLang or CSV files.

Two commands::

    mote-error coverage PRED                 # no ground truth: coverage and overlap
    mote-error mote GT PRED --ssus infer     # MOTe against ground truth

``GT`` and ``PRED`` are each a file or a folder. Each file's format is read
from the file itself (PAGE, ALTO and METS by their root element, DocLang by
``.dclg`` / ``.dclx``, CSV by ``.csv``), so a folder can mix formats and the
two sides need not match. Files are paired by name without the extension
(``0015.xml`` with ``0015.dclg``), and the pages inside a pair in order;
two single files are a pair whatever their names. A
CSV with a ``filename`` column holds many pages, each paired by that name.

The command is glue only: every number comes from :func:`~mote_error.mote`
or :func:`~mote_error.page_coverage`.
"""

import argparse
import sys
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import pandas as pd

from mote_error.evaluation import mote, page_coverage
from mote_error.readers import (
    TextRegions,
    _mets_alto_files,
    read_alto_pages,
    read_doclang_pages,
    read_mets_pages,
    read_page_xml,
)
from mote_error.tagging import tag_ssus

FORMATS = ("page", "alto", "mets", "doclang", "csv")
_ROOTS = {"pcgts": "page", "alto": "alto", "mets": "mets"}

# A document: its pages, read lazily so one bad file does not stop the run.
Document = Callable[[], List[TextRegions]]


class _Skip(Exception):
    """A document or page that cannot be scored; the run carries on."""


# ---------------------------------------------------------------------------
# Finding and reading files
# ---------------------------------------------------------------------------


def detect_format(path: Path) -> Optional[str]:
    """The file's format, or None when it is none the command reads."""
    suffix = path.suffix.lower()
    if suffix in (".dclg", ".dclx"):
        return "doclang"
    if suffix == ".csv":
        return "csv"
    if suffix != ".xml":
        return None
    try:
        for _, el in ET.iterparse(path, events=("start",)):
            return _ROOTS.get(el.tag.rsplit("}", 1)[-1].lower())
    except ET.ParseError:
        return None
    return None


def _xml_files(folder: Path) -> List[Path]:
    """The folder's files, less the ALTO files its METS files link (read through the METS)."""
    files = sorted(p for p in folder.iterdir() if p.is_file() and not p.name.startswith("."))
    linked = set()
    for p in files:
        if p.suffix.lower() == ".xml" and detect_format(p) == "mets":
            root = ET.parse(p).getroot()
            linked.update(f.resolve() for f in _mets_alto_files(root, p.parent).values())
    return [p for p in files if p.resolve() not in linked]


def _reader(path: Path, fmt: str) -> Document:
    if fmt == "page":
        return lambda: [read_page_xml(path)]
    if fmt == "alto":
        return lambda: read_alto_pages(path)
    if fmt == "mets":
        return lambda: read_mets_pages(path)
    return lambda: read_doclang_pages(path)


def collect(source: Path) -> Dict[str, Document]:
    """``{name: pages}`` for a file or folder; the name is the file name without extension."""
    if not source.exists():
        raise SystemExit(f"mote-error: {source} does not exist")
    files = _xml_files(source) if source.is_dir() else [source]
    docs: Dict[str, Document] = {}
    where: Dict[str, Path] = {}

    def add(name: str, doc: Document, path: Path) -> None:
        if name in docs:
            raise SystemExit(f"mote-error: two files are both named {name!r} ({where[name]} and {path}); "
                             "files are paired by name, so names must be unique")
        docs[name], where[name] = doc, path

    for path in files:
        fmt = detect_format(path)
        if fmt is None:
            if not source.is_dir():
                raise SystemExit(f"mote-error: {path} is not PAGE, ALTO, METS, DocLang (.dclg/.dclx) or CSV")
            continue
        if fmt != "csv":
            add(path.stem, _reader(path, fmt), path)
            continue
        df = pd.read_csv(path)
        if "filename" not in df.columns:
            add(path.stem, lambda df=df: [TextRegions.from_dataframe(df)], path)
            continue
        for name, page in TextRegions.pages_from_dataframe(df).items():
            add(Path(str(name)).stem, lambda page=page: [page], path)
    if not docs:
        raise SystemExit(f"mote-error: no PAGE, ALTO, METS, DocLang or CSV files in {source}")
    return docs


def _read(name: str, doc: Document, side: str) -> List[TextRegions]:
    try:
        return doc()
    except Exception as e:  # a malformed file: report it and carry on
        raise _Skip(f"cannot read the {side} file: {e}") from e


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def _ground_truth(page: TextRegions, ssus: str):
    if ssus == "per-region":
        return page.to_ground_truth("per_region")
    if ssus == "infer":
        try:
            return page.to_ground_truth(tag_ssus(page))
        except ValueError as e:
            raise _Skip(str(e)) from e
    if page.ssu_ids is None:
        raise _Skip("the ground truth records no SSUs. Use --ssus infer to infer them from the "
                    "file's classes, or --ssus per-region to make each region its own SSU")
    return page.to_ground_truth()


def _rows_coverage(name: str, pages: List[TextRegions], max_canvas: int) -> List[dict]:
    rows = []
    for i, page in enumerate(pages):
        row = {"file": name, "page": i, "n_pred": len(page)}
        try:
            row.update(page_coverage(page.to_predictions(), max_canvas=max_canvas).as_dict())
        except ValueError as e:
            row["error"] = str(e)
        rows.append(row)
    return rows


def _rows_mote(name: str, gt_pages: List[TextRegions], pred_pages: List[TextRegions],
               ssus: str, max_canvas: int) -> List[dict]:
    if len(gt_pages) != len(pred_pages):
        raise _Skip(f"the ground truth has {len(gt_pages)} pages and the predictions {len(pred_pages)}")
    rows = []
    for i, (g, p) in enumerate(zip(gt_pages, pred_pages)):
        row = {"file": name, "page": i, "n_gt": len(g), "n_pred": len(p)}
        try:
            row.update(mote(_ground_truth(g, ssus), p.to_predictions(), max_canvas=max_canvas).as_dict())
        except (_Skip, ValueError) as e:
            row["error"] = str(e)
        rows.append(row)
    return rows


def _guarded(name: str, run: Callable[[], List[dict]]) -> List[dict]:
    """Run one document, turning failures into an error row and warnings into stderr notes."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            rows = run()
        except _Skip as e:
            rows = [{"file": name, "error": str(e)}]
    for msg in dict.fromkeys(str(w.message) for w in caught):
        print(f"{name}: warning: {msg}", file=sys.stderr)
    return rows


def run_coverage(pred: Path, max_canvas: int = 2000) -> pd.DataFrame:
    """One row per predicted page: coverage and overlap (see :func:`~mote_error.page_coverage`)."""
    rows: List[dict] = []
    for name, doc in collect(pred).items():
        rows += _guarded(name, lambda: _rows_coverage(name, _read(name, doc, "predictions"), max_canvas))
    return _frame(rows, ["file", "page", "coverage", "overlap", "n_pred"])


def run_mote(gt: Path, pred: Path, ssus: str = "file", max_canvas: int = 2000) -> pd.DataFrame:
    """One row per ground-truth page: MOTe and its parts against the paired predictions."""
    gt_docs, pred_docs = collect(gt), collect(pred)
    if gt.is_file() and pred.is_file() and len(gt_docs) == len(pred_docs) == 1:
        pred_docs = {next(iter(gt_docs)): next(iter(pred_docs.values()))}  # two files: a pair, whatever their names
    rows: List[dict] = []
    for name, gdoc in gt_docs.items():
        if name not in pred_docs:
            rows.append({"file": name, "error": "no predictions file with this name"})
            continue
        pdoc = pred_docs[name]
        rows += _guarded(name, lambda: _rows_mote(
            name, _read(name, gdoc, "ground-truth"), _read(name, pdoc, "predictions"), ssus, max_canvas))
    for name in pred_docs:
        if name not in gt_docs:
            print(f"{name}: warning: predictions with no ground-truth file of this name; not scored",
                  file=sys.stderr)
    return _frame(rows, ["file", "page", "mote", "missing", "overlap", "trespass", "excess", "n_gt", "n_pred"])


def _frame(rows: List[dict], columns: List[str]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=columns + ["error"])
    df["page"] = df["page"].astype("Int64")
    if df["error"].isna().all():
        df = df.drop(columns="error")
    return df


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def summary(df: pd.DataFrame, metrics: Sequence[str]) -> str:
    """Per-page mean and median of each metric (never pooled by area), and the page counts."""
    ok = df[df["error"].isna()] if "error" in df else df
    lines = [f"{len(ok)} pages scored" + (f", {len(df) - len(ok)} not scored" if len(ok) < len(df) else "")]
    if len(ok):
        stats = ok[list(metrics)].agg(["mean", "median"])
        lines.append(stats.to_string(float_format=lambda v: f"{v:.3f}"))
    return "\n".join(lines)


def _report(df: pd.DataFrame, metrics: Sequence[str], out: Optional[Path]) -> int:
    if out is not None:
        df.to_csv(out, index=False)
        print(f"wrote {len(df)} rows to {out}" + (" (why pages were not scored is in its error column)"
                                                  if "error" in df else ""))
    else:
        scored = df.drop(columns="error") if "error" in df else df
        print(scored.to_string(index=False, float_format=lambda v: f"{v:.3f}", na_rep=""))
        print()
        if "error" in df:
            for _, r in df[df["error"].notna()].iterrows():
                where = r["file"] if pd.isna(r["page"]) else f"{r['file']} page {r['page']}"
                print(f"not scored: {where}: {r['error']}")
            print()
    print(summary(df, metrics))
    ok = df["error"].isna().sum() if "error" in df else len(df)
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mote-error",
        description="Score page layouts in PAGE, ALTO, METS, DocLang or CSV files. Each file's format "
                    "is read from the file, so formats can be mixed. Files are paired by name "
                    "without the extension.")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("-o", "--out", type=Path, help="write one row per page to this CSV file "
                       "(otherwise the rows are printed)")
        p.add_argument("--max-canvas", type=int, default=2000, metavar="PX",
                       help="longest side of the raster canvas, when one is needed (default 2000)")

    cov = sub.add_parser(
        "coverage", help="coverage and overlap of predicted layouts, with no ground truth",
        description="The share of each page the predictions cover, and the share covered more than "
                    "once. No ground truth is needed, so this suits checking a digitisation run: "
                    "compare pages with each other and look at the outliers.")
    cov.add_argument("pred", type=Path, help="a predictions file or folder")
    common(cov)

    mo = sub.add_parser(
        "mote", help="the MOTe error of predicted layouts against ground truth",
        description="MOTe (Missing, Overlap, Trespass) and Excess of each page, against ground truth.")
    mo.add_argument("gt", type=Path, help="a ground-truth file or folder")
    mo.add_argument("pred", type=Path, help="a predictions file or folder")
    mo.add_argument("--ssus", choices=("file", "infer", "per-region"), default="file",
                    help="where the ground truth's SSUs come from: 'file', the SSUs the files record "
                         "(the default; an error if they record none); 'infer', inferred from the "
                         "files' classes and reading order (tag_ssus; METS articles are respected); "
                         "'per-region', each region its own SSU")
    common(mo)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "coverage":
        return _report(run_coverage(args.pred, args.max_canvas), ["coverage", "overlap"], args.out)
    df = run_mote(args.gt, args.pred, args.ssus, args.max_canvas)
    return _report(df, ["mote", "missing", "overlap", "trespass", "excess"], args.out)


if __name__ == "__main__":
    sys.exit(main())
