"""Tests for the bundled Spiritualist page.

The assets ship inside the package, so these also guard against an asset
being lost (to a .gitignore rule, or package-data): the loader raising
FileNotFoundError is the first failure this suite exists to catch.
"""

from importlib.resources import files

import numpy as np
import pytest

from mote_error import GroundTruthChars, cev, cpe, load_spiritualist_example, mote, read_alto, spiritualist_files

ASSETS = files("mote_error") / "assets" / "spiritualist_p15"


@pytest.fixture(scope="module")
def example():
    return load_spiritualist_example()


def test_assets_are_shipped():
    names = {p.name for p in ASSETS.iterdir()}
    assert {"spiritualist_p15.jpg", "ground_truth.xml", "tesseract.xml",
            "granite_docling.dclg", "mets.xml", "synthetic_boxes.csv", "tesseract_on_gt.json", "tesseract_on_synthetic.json",
            "README.md"} <= names


def test_no_local_paths_in_the_files():
    for name in ("ground_truth.xml", "tesseract.xml", "granite_docling.dclg"):
        text = (ASSETS / name).read_text(encoding="utf-8")
        assert "/home/" not in text and "\\Users\\" not in text, name


def test_ground_truth(example):
    h, w = example.image.shape
    assert example.image.dtype == np.uint8 and (w, h) == (1239, 1754)
    r = example.regions
    assert r.image_size == (w, h) and len(r) == 61
    assert set(r.labels) == {"text", "heading", "page_header", "list"}
    assert len(set(r.ssu_ids)) == 17
    words = example.words
    assert len(words) == 5176 and all(i is not None for i in words.region_index)
    assert len(set(words.line_index)) == 609
    # every word lies inside its block (to the 0.01 px the file rounds positions and widths to)
    for poly, k in zip(words.polygons, words.region_index):
        b = r.polygons[k]
        assert (poly.min(0) >= b.min(0) - 0.02).all() and (poly.max(0) <= b.max(0) + 0.02).all()


def test_chars_follow_the_words(example):
    chars, words = example.chars, example.words
    assert len(chars) == sum(len("".join(t.split())) for t in words.texts)
    assert chars.ssu_id.nunique() == 17 and chars.ssu_class.notna().all()
    assert ((chars.x >= 0) & (chars.x + chars.width <= example.image.shape[1] + 1e-6)).all()
    uniform = load_spiritualist_example(widths="uniform").chars
    assert np.allclose(chars.width.groupby(chars.word_index).sum(),
                       uniform.width.groupby(uniform.word_index).sum())


def test_scores_run_on_both_models(example):
    gt = example.regions.to_ground_truth()
    gt_chars = GroundTruthChars.from_char_table(example.chars, image_size=example.regions.image_size)
    assert set(example.predictions) == {"granite_docling", "tesseract"}
    for page in example.predictions.values():
        assert page.image_size == example.regions.image_size and len(page) > 0
        preds = page.to_predictions()
        assert 0 <= mote(gt, preds).mote <= 1
        assert cpe(gt_chars, preds).page.cpe >= 0


def test_synthetic_parse_shows_every_failure(example):
    """The hand-made parse exists to show each MOTe state; keep it doing so."""
    gt = example.regions.to_ground_truth()
    result = mote(gt, example.synthetic)
    assert len(example.synthetic) == 20
    for part in ("missing", "overlap", "trespass", "excess"):
        assert getattr(result, part) > 0.03, part
    gt_chars = GroundTruthChars.from_char_table(example.chars, image_size=example.regions.image_size)
    assert cpe(gt_chars, example.synthetic).page.overlap_trespass > 0


def test_ocr_on_gt_and_synthetic(example):
    gt_chars = GroundTruthChars.from_char_table(example.chars, image_size=example.regions.image_size)
    assert set(example.ocr_on_gt) == set(example.chars.ssu_id)
    assert len(example.synthetic_ocr) == len(example.synthetic)
    tesseract = example.predictions["tesseract"]
    real = cev(gt_chars, list(tesseract.texts), preds=tesseract.to_predictions(), ocr_on_gt=example.ocr_on_gt)
    flawed = cev(gt_chars, example.synthetic_ocr, preds=example.synthetic, ocr_on_gt=example.ocr_on_gt)
    assert real.d_ocr == flawed.d_ocr          # the same OCR of the same GT regions
    assert flawed.d_pars > 2 * real.d_pars     # the broken layout's errors go to parsing
    assert flawed.d_total > real.d_total


def test_spiritualist_files():
    paths = spiritualist_files()
    assert {"ground_truth.xml", "mets.xml", "granite_docling.dclg", "spiritualist_p15.jpg"} <= set(paths)
    assert all(p.exists() for p in paths.values())
    assert len(read_alto(paths["ground_truth.xml"])) == 61


def test_cpe_result_prints_rates_and_keeps_counts(example):
    gt_chars = GroundTruthChars.from_char_table(example.chars, image_size=example.regions.image_size)
    result = cpe(gt_chars, example.synthetic)
    assert str(result).startswith(f"CPE={result.cpe:.3f}  (Missing=")
    d = result.as_dict()
    assert d["cpe"] == result.page.cpe and d["n_missing"] == result.page.missing
    assert d["missing"] == result.page.missing / result.page.n_chars
