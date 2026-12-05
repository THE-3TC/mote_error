"""Character Parsing Error (CPE): what happens to each GT character under a predicted layout.

CPE counts erroneous parsing events per GT character, assuming perfect OCR.
It is functionally a character-level version of MOTe error, however it describes
characters that are both overlap and trespass as their own class.
Each prediction containing a GT character emits it once. Every emission gets
one label, and every character that is never emitted is missing:

    correct           first emission in the character's own GT region
    overlap           any further emission in its own region
    trespass          first emission, if it never reaches its own region
    overlap_trespass  any other emission in another region
    missing           never emitted

    CPE = (missing + overlap + trespass + overlap_trespass) / GT characters

Unlike SpACER, characters are identified by position, so errors never cancel
or pair off. Reading order and OCR errors are not seen.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, Iterable, Optional

import numpy as np

from mote_error._distributions import PredRegions, build_R_spatial
from mote_error.ocr import assign_to_gt
from mote_error.types import CPECounts, CPEResult, RegionChars


def pool_cpe(counts: Iterable[CPECounts]) -> CPECounts:
    """Sum CPE counts over any set of GT regions: one page, or a whole dataset."""
    counts = list(counts)
    names = CPECounts.__dataclass_fields__
    return CPECounts(**{n: sum(getattr(c, n) for c in counts) for n in names})


def cpe(
    gt_chars: RegionChars,
    pred_regions: PredRegions,
    pred_to_gt: Optional[Dict[int, int]] = None,
) -> CPEResult:
    """Character Parsing Error of a set of predicted regions.

    Errors are charged to the GT region a character belongs to; ``received``
    counts the foreign characters a region takes in. A GT region should be a
    unit whose text belongs together, such as an SSU: with finer GT, a
    prediction spanning several regions trespasses even if its text is right.

    Args:
        gt_chars:     GT characters with pixel midpoints and GT region ids.
        pred_regions: Pixel membership for predicted regions, or an (M, 4)
                      array of [x, y, w, h] boxes.
        pred_to_gt:   GT region id of each predicted region id. Defaults to
                      :func:`~mote_error.ocr.assign_to_gt`. Regions left out
                      belong to no GT region, so whatever they emit is foreign.

    Returns:
        :class:`~mote_error.types.CPEResult`.
    """
    if pred_to_gt is None:
        pred_to_gt = assign_to_gt(gt_chars, pred_regions)

    n = len(gt_chars.tokens)
    region = gt_chars.region_ids
    own = np.zeros(n, dtype=int)
    foreign = np.zeros(n, dtype=int)
    received: Dict[Optional[int], int] = {}

    # Join on character index, so each prediction lists the characters it holds
    _, per_pred = build_R_spatial(replace(gt_chars, tokens=np.arange(n)), pred_regions)
    for j, chars in per_pred.items():
        idx = np.fromiter(chars, dtype=int)
        owner = pred_to_gt.get(j)
        is_own = np.zeros(len(idx), dtype=bool) if owner is None else region[idx] == owner
        own[idx] += is_own
        foreign[idx] += ~is_own
        if not is_own.all():
            received[owner] = received.get(owner, 0) + int((~is_own).sum())

    trespass = (own == 0) & (foreign > 0)
    columns = {
        "missing": (own + foreign) == 0,
        "overlap": np.maximum(own - 1, 0),
        "trespass": trespass,
        "overlap_trespass": foreign - trespass,
        "correct": own > 0,
    }
    ids = sorted(set(region.tolist()) | set(received), key=lambda k: (k is None, k))
    units = {}
    for g in ids:
        mask = np.zeros(n, dtype=bool) if g is None else region == g
        units[g] = CPECounts(
            **{name: int(v[mask].sum()) for name, v in columns.items()},
            received=received.get(g, 0),
            n_chars=int(mask.sum()),
        )
    return CPEResult(page=pool_cpe(units.values()), units=units, own=own, foreign=foreign)
