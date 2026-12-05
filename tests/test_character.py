"""Tests for the Character Parsing Error."""

import numpy as np
import pytest

from mote_error.core import (
    RegionChars,
    RegionPixels,
    chars_to_region_chars,
    cpe,
    load_limerick_example,
    pool_cpe,
    spacer_decomp_spatial,
)


def _line(region_ids, tokens=None):
    """Characters in a row, one per unit of x."""
    n = len(region_ids)
    return RegionChars(
        tokens=np.array(list(tokens or "a" * n), dtype=object),
        xs=np.arange(n), ys=np.zeros(n, int), region_ids=np.array(region_ids),
    )


def _boxes(*spans):
    return np.array([[a, 0, b - a, 1] for a, b in spans], dtype=float).reshape(-1, 4)


def _events(c):
    return c.missing, c.overlap, c.trespass, c.overlap_trespass, c.correct


def test_perfect_and_empty():
    gt = _line([1, 1, 2])
    assert _events(cpe(gt, _boxes((0, 2), (2, 3))).page) == (0, 0, 0, 0, 3)
    none = cpe(gt, _boxes()).page
    assert _events(none) == (3, 0, 0, 0, 0)
    assert none.cpe == 1.0 and none.covered == 0


@pytest.mark.parametrize("k, t, expected", [
    # covered five times: four own predictions and one foreign
    (4, 1, (0, 3, 0, 1, 1)),
    (5, 0, (0, 4, 0, 0, 1)),
    (0, 3, (0, 0, 1, 2, 0)),
    (0, 1, (0, 0, 1, 0, 0)),
    (1, 1, (0, 0, 0, 1, 1)),
    (0, 0, (1, 0, 0, 0, 0)),
])
def test_events_of_one_character(k, t, expected):
    gt = _line([1, 2])
    spans = [(0, 1)] * (k + t)
    result = cpe(gt, _boxes(*spans), pred_to_gt={j: 1 if j < k else 2 for j in range(k + t)})
    assert _events(result.units[1]) == expected
    assert (result.own[0], result.foreign[0]) == (k, t)
    assert result.units[2].received == t


def test_merged_regions_and_ranking():
    result = cpe(_line([1, 1, 1, 2, 3, 3]), _boxes((0, 4)))
    assert result.units[2].trespass == 1 and result.units[1].received == 1
    assert result.units[3].missing == 2
    assert [g for g, _ in result.ranked()] == [2, 3, 1]
    assert result.page.cpe == pytest.approx(3 / 6)


def test_fine_predictions_cost_nothing():
    assert cpe(_line([1, 1, 2, 2]), _boxes((0, 1), (1, 2), (2, 3), (3, 4))).page.cpe == 0.0


def test_unassigned_prediction_is_foreign():
    result = cpe(_line([0]), _boxes((0, 1)), pred_to_gt={})
    assert result.units[0].trespass == 1
    assert result.units[None].received == 1 and result.units[None].cpe is None
    assert result.page.n_chars == 1


def test_pixels_match_boxes():
    gt = _line([1, 1, 2, 2])
    pixels = RegionPixels(
        region_ids=np.array([0, 0, 0, 1, 1]), xs=np.array([0, 1, 2, 2, 3]), ys=np.zeros(5, int)
    )
    a, b = cpe(gt, pixels), cpe(gt, _boxes((0, 3), (2, 4)))
    assert a.page == b.page and a.units == b.units


def test_random_pages_identities_and_spacer_bound():
    rng = np.random.default_rng(1)
    pages = []
    for _ in range(200):
        n = 24
        gt = _line([i // 6 for i in range(n)], "".join(rng.choice(list("abc"), n)))
        spans = [(a, a + rng.integers(1, 14)) for a in rng.integers(0, n, rng.integers(0, 6))]
        boxes = _boxes(*spans)
        result = cpe(gt, boxes)
        p = result.page
        assert p.missing + p.correct + p.trespass == n
        assert p.correct + p.overlap + p.trespass + p.overlap_trespass == sum(min(b, n) - a for a, b in spans)
        assert p.received == p.trespass + p.overlap_trespass
        # micro d_pars pairs lost and gained characters within a unit; CPE does not
        micro = spacer_decomp_spatial(gt, boxes, {}, {}).d_pars_micro
        assert micro * n <= p.errors + p.trespass + 1e-9
        pages.append(p)
    pooled = pool_cpe(pages)
    assert pooled.n_chars == 200 * 24
    assert pooled.cpe == pytest.approx(np.mean([p.cpe for p in pages]))


def test_limerick_example():
    chars, _, preds = load_limerick_example()
    boxes = np.array([[b["x"], b["y"], b["width"], b["height"]] for b in preds], dtype=float)
    result = cpe(chars_to_region_chars(chars), boxes)
    assert _events(result.page) == (41, 32, 31, 20, 353)
    assert result.page.covered == 384
    assert result.page.cpe == pytest.approx(124 / 425)
    assert result.units[2].received == 51
