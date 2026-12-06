"""Infer SSU ids from a page's classes, reading order and geometry.

An SSU (Structural Semantic Unit) is a run of text that belongs together.
When a file does not state its SSUs, the tagger infers them with one rule:

    Two regions are in the same SSU when they have the same class, are
    consecutive in reading order, and the second sits directly below the
    first (overlapping it horizontally, with a gap under ``max_gap``).

So a change of class (a heading after a paragraph), a column break, or a
gap ends an SSU. Two articles with no heading between them, whose paragraphs
touch, become one SSU: nothing in the file separates them.

Classes are only ever the ones the file states, never guessed:

- PAGE: each ``TextRegion``'s ``type``.
- ALTO: the ``LABEL`` of the tag each element's ``TAGREFS`` points to.
- METS: the ``TYPE`` of the logical ``div`` listing each region, unless
  the ALTO file has ``TAGREFS`` classes.
- DocLang: each region's element name (``heading``, ``text``, ...).

Only whether two classes are equal matters, not what they mean, so any
vocabulary works. Order comes from PAGE's ``<ReadingOrder>`` or METS
articles when the file has them, otherwise from the order of the elements in
the file. No SSU crosses a reading-order group, so no SSU crosses a METS
article.
"""

from __future__ import annotations

import warnings
from typing import List, Optional, Tuple

from mote_error.readers import TextRegions

_Box = Tuple[float, float, float, float]  # x1, y1, x2, y2


def _no_classes(regions: TextRegions) -> ValueError:
    if regions.source_format == "mets":
        hint = ("Neither the METS logical structMap (div TYPEs) nor the ALTO TAGREFS give "
                "these regions classes, so SSUs cannot be inferred without guessing them.")
    elif regions.source_format == "alto":
        hint = ("This ALTO file has no TAGREFS pointing to <Tags>, so it states no classes, "
                "and SSUs cannot be inferred without guessing them.")
    elif regions.level != "region":
        hint = "PAGE gives classes (the type attribute) only on TextRegions: read with level='region'."
    else:
        hint = "These TextRegions have no type attribute."
    return ValueError(
        f"{hint} Pass your own ssu_ids to to_ground_truth(), or use "
        "to_ground_truth('per_region') to make each region its own SSU."
    )


def _continues(a: _Box, b: _Box, max_gap: float, min_overlap: float = 0.5) -> bool:
    """Whether ``b`` sits directly below ``a``: overlapping in x, a small gap in y."""
    overlap = min(a[2], b[2]) - max(a[0], b[0])
    narrower = max(1e-9, min(a[2] - a[0], b[2] - b[0]))
    if overlap / narrower <= min_overlap:
        return False
    below = (b[1] + b[3]) / 2 > (a[1] + a[3]) / 2
    return below and b[1] - a[3] <= max_gap


def tag_ssus(regions: TextRegions, *, max_gap: float = 0.01) -> List[str]:
    """Infer an SSU id for each region, from the file's classes, order and geometry.

    Use the result as ``regions.to_ground_truth(tag_ssus(regions))``. The ids
    are plain strings, so they can be checked or corrected first.

    A region joins the SSU of the region before it in reading order when both
    have the same class and it sits directly below that region: overlapping
    it horizontally by more than half the narrower one, with a vertical gap
    of at most ``max_gap``. Otherwise it starts a new SSU. Non-text regions
    (images, graphics, ...) and tables are always their own SSU, as are regions the
    reading order does not reach; the latter need no class.

    Args:
        regions: A page from :func:`~mote_error.read_page_xml` (at
            ``level="region"``), :func:`~mote_error.read_alto`,
            :func:`~mote_error.read_mets` or :func:`~mote_error.read_doclang`.
        max_gap: The largest vertical gap between two regions of one SSU, as
            a fraction of the page height. The default, 1%, covers about 97%
            of the gaps between consecutive paragraphs in HNLA2013.

    Raises:
        ValueError: When a region in the reading order has no class.
            Classes are never guessed.
    """
    n = len(regions)
    if n == 0:
        return []
    if regions.labels is None:
        raise _no_classes(regions)
    labels: List[Optional[str]] = list(regions.labels)
    is_text = regions.is_text if regions.is_text is not None else [True] * n
    # A table is one SSU, never joined to its neighbours
    joins = [is_text[i] and not (regions.is_table and regions.is_table[i]) for i in range(n)]

    if regions.reading_order is None:
        if regions.source_format == "page":
            warnings.warn("this PAGE file has no <ReadingOrder>; using the order of the regions "
                          "in the file", UserWarning, stacklevel=2)
        groups = [list(range(n))]
    else:
        groups = regions.reading_order

    # Regions in no group become their own SSU, so only grouped regions need a class
    grouped = {i for g in groups for i in g}
    missing = sum(labels[i] is None for i in grouped)
    if missing and missing == sum(is_text[i] for i in grouped):
        raise _no_classes(regions)  # no text region has a class: the file gives none
    if missing:
        raise ValueError(
            f"{missing} of {len(grouped)} regions have no class, so they cannot be placed in an SSU "
            "without guessing. Add classes to the file, or pass your own ssu_ids to to_ground_truth().")

    boxes: List[_Box] = [
        (float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max()))
        for p in regions.polygons
    ]
    height = regions.image_size[1] if regions.image_size else max(b[3] for b in boxes)
    gap = max_gap * height

    ids: List[Optional[str]] = [None] * n
    count = 0
    for group in groups:
        prev = None
        for i in group:
            if ids[i] is not None:  # a region counts in its first group only
                continue
            if (prev is not None and joins[i] and joins[prev] and labels[i] == labels[prev]
                    and _continues(boxes[prev], boxes[i], gap)):
                ids[i] = ids[prev]
            else:
                count += 1
                ids[i] = f"ssu{count}.{labels[i]}"
            prev = i
    for i in range(n):
        if ids[i] is None:
            count += 1
            ids[i] = f"ssu{count}" if labels[i] is None else f"ssu{count}.{labels[i]}"
    return ids  # type: ignore[return-value]


__all__ = ["tag_ssus"]
