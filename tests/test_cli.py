"""The mote-error command, on the bundled Spiritualist page (p. 15)."""

import shutil
import subprocess
import sys
from importlib.resources import files
from pathlib import Path

import pandas as pd
import pytest

from mote_error import mote, read_alto
from mote_error.cli import detect_format, main, run_coverage, run_mote

ASSETS = Path(str(files("mote_error") / "assets" / "spiritualist_p15"))


@pytest.fixture
def run(tmp_path):
    """Folders: gt/ (ALTO with SSUs), granite/ (DocLang), tess/ (ALTO, no classes)."""
    for folder, src, name in [("gt", "ground_truth.xml", "p15.xml"),
                              ("granite", "granite_docling.dclg", "p15.dclg"),
                              ("tess", "tesseract.xml", "p15.xml")]:
        (tmp_path / folder).mkdir()
        shutil.copy(ASSETS / src, tmp_path / folder / name)
    return tmp_path


def test_detect_format():
    assert detect_format(ASSETS / "ground_truth.xml") == "alto"
    assert detect_format(ASSETS / "mets.xml") == "mets"
    assert detect_format(ASSETS / "granite_docling.dclg") == "doclang"
    assert detect_format(ASSETS / "synthetic_boxes.csv") == "csv"
    assert detect_format(ASSETS / "spiritualist_p15.jpg") is None


def test_mote_matches_the_api(run):
    df = run_mote(run / "gt", run / "granite")
    gt = read_alto(ASSETS / "ground_truth.xml").to_ground_truth()
    from mote_error import read_doclang
    expected = mote(gt, read_doclang(ASSETS / "granite_docling.dclg").to_predictions())
    assert len(df) == 1 and "error" not in df
    assert df.loc[0, "mote"] == pytest.approx(expected.mote)
    assert df.loc[0, "excess"] == pytest.approx(expected.excess)
    assert (df.loc[0, "n_gt"], df.loc[0, "n_pred"]) == (61, 65)


def test_coverage(run):
    df = run_coverage(run / "granite")
    assert df.loc[0, "coverage"] == pytest.approx(0.722, abs=1e-3)
    assert df.loc[0, "overlap"] == pytest.approx(0.001, abs=1e-3)


def test_ssu_routes(run):
    stored = run_mote(run / "gt", run / "tess", ssus="file").loc[0, "mote"]
    inferred = run_mote(run / "gt", run / "tess", ssus="infer").loc[0, "mote"]
    per_region = run_mote(run / "gt", run / "tess", ssus="per-region").loc[0, "mote"]
    assert stored == pytest.approx(inferred)
    assert per_region > stored


def test_no_ssus_in_the_file_is_an_error_row(run):
    df = run_mote(run / "tess", run / "gt", ssus="file")  # Tesseract as ground truth: no SSUs
    assert "--ssus infer" in df.loc[0, "error"]
    df = run_mote(run / "tess", run / "gt", ssus="infer")  # ... and no classes to infer them from
    assert "class" in df.loc[0, "error"]


def test_two_files_pair_whatever_their_names():
    df = run_mote(ASSETS / "mets.xml", ASSETS / "tesseract.xml")
    assert "error" not in df and df.loc[0, "mote"] == pytest.approx(0.060, abs=1e-3)


def test_mets_linked_alto_is_not_read_twice(tmp_path):
    for name in ("mets.xml", "ground_truth.xml"):
        shutil.copy(ASSETS / name, tmp_path / name)
    df = run_coverage(tmp_path)
    assert list(df["file"]) == ["mets"]


def test_bad_file_does_not_stop_the_run(run):
    (run / "granite" / "broken.dclg").write_text("<doclang><text>a & b</text>", encoding="utf-8")
    df = run_coverage(run / "granite")
    assert set(df["file"]) == {"broken", "p15"}
    assert df.set_index("file").loc["broken", "error"].startswith("cannot read")
    assert pd.isna(df.set_index("file").loc["p15", "error"])


def test_unpaired_files(run, capsys):
    shutil.copy(ASSETS / "tesseract.xml", run / "gt" / "other.xml")
    shutil.copy(ASSETS / "tesseract.xml", run / "tess" / "extra.xml")
    df = run_mote(run / "gt", run / "tess")
    assert df.set_index("file").loc["other", "error"] == "no predictions file with this name"
    assert "extra: warning" in capsys.readouterr().err


def test_csv_with_filename_column_pairs_each_page(run, tmp_path):
    tess = read_alto(ASSETS / "tesseract.xml")
    csv = tmp_path / "all_predictions.csv"
    tess.to_dataframe(filename="scans/p15.jpg").to_csv(csv, index=False)
    from_csv = run_mote(run / "gt", csv).loc[0, "mote"]
    from_alto = run_mote(run / "gt", run / "tess").loc[0, "mote"]
    assert from_csv == pytest.approx(from_alto)


def test_main_writes_csv_and_summary(run, tmp_path, capsys):
    out = tmp_path / "scores.csv"
    assert main(["mote", str(run / "gt"), str(run / "granite"), "-o", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "1 pages scored" in printed and "median" in printed
    assert list(pd.read_csv(out).columns[:3]) == ["file", "page", "mote"]


def test_main_exit_code_when_nothing_scored(run):
    assert main(["mote", str(run / "tess"), str(run / "gt")]) == 1


def test_python_dash_m(run):
    r = subprocess.run([sys.executable, "-m", "mote_error", "coverage", str(run / "granite")],
                       capture_output=True, text=True, check=True)
    assert "coverage" in r.stdout and "0.722" in r.stdout
