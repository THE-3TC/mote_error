"""
Character positions inferred from word boxes.

Most ground truth and OCR output records words, not characters. CPE and the
spatial CEV need each character's position, so :func:`words_to_chars` shares
each word's box among its characters. This is an inference, made here as its
own step: it works on words from any source (an ALTO or PAGE file read at
word level, or a DataFrame).
"""

from __future__ import annotations

import unicodedata
import warnings
from typing import Any, Dict, Hashable, List, Optional, Union

import numpy as np

from mote_error.readers import TextRegions

# Relative widths of characters, for sharing a word's box among its characters:
# the advance widths of Adobe's Times-Roman (in 1/1000 em), a typical serif text
# face. Proportions, not exact for any particular type: a full stop or comma is
# half a lowercase letter, "m" or "W" nearly twice one, capitals wider than
# lowercase. A character not listed takes its base letter's width (``é`` as
# ``e``), or else 500.
TIMES_ROMAN_WIDTHS: Dict[str, float] = {
    **dict(zip("abcdefghijklmnopqrstuvwxyz",
               [444, 500, 444, 500, 444, 333, 500, 500, 278, 278, 500, 278, 778,
                500, 500, 500, 500, 333, 389, 278, 500, 500, 722, 500, 500, 444])),
    **dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ",
               [722, 667, 667, 722, 611, 556, 722, 722, 333, 389, 722, 611, 889,
                722, 722, 556, 722, 667, 556, 611, 722, 722, 944, 722, 722, 611])),
    **dict.fromkeys("0123456789", 500),
    ".": 250, ",": 250, ":": 278, ";": 278, "!": 333, "?": 444, "'": 333, '"': 408,
    "‘": 333, "’": 333, "“": 444, "”": 444, "(": 333, ")": 333,
    "[": 333, "]": 333, "-": 333, "–": 500, "—": 1000, "…": 1000,
    "/": 278, "&": 778, "*": 500, "%": 833, "$": 500, "£": 500, "@": 921,
}

CHAR_COLUMNS = ["char", "x", "y", "width", "height", "word_index", "line_index", "region_index",
                "ssu_id", "ssu_label", "ssu_class", "char_order"]


def _width(c: str, table: Dict[str, float]) -> float:
    if c in table:
        return table[c]
    return table.get(unicodedata.normalize("NFD", c)[:1], 500.0)


def words_to_chars(
    words: Union[TextRegions, Any],
    regions: Optional[TextRegions] = None,
    *,
    widths: Union[str, Dict[str, float]] = "times_roman",
) -> Any:
    """Character positions inferred from word boxes, as a character table.

    Each word's box is shared among its characters, left to right: each
    character takes the word's full height and a slice of its width. Tested
    on rendered pages with true character boxes (SpACER,
    ``measure_positional_cer_v2.py``), Times-Roman widths put 97% of
    character centres inside the true box, against 89% for an equal split,
    in five fonts none of which is Times.

    Args:
        words: The words: a :class:`TextRegions` read at word level, or a
            DataFrame in the format of :meth:`TextRegions.from_dataframe`
            (``text``, ``x``, ``y``, ``width``, ``height``, and optionally
            ``ssu_id``, ``class``, ``region_index``, ``line_index``).
        regions: The regions the words belong to, through
            :attr:`TextRegions.region_index`, such as the same file read at
            region level. Each word then takes its region's SSU and class.
            Without it, the words' own SSUs and classes are used.
        widths: How to share a word's width: ``"times_roman"`` in proportion
            to :data:`TIMES_ROMAN_WIDTHS`, ``"uniform"`` equally, or your own
            ``{character: width}`` (other characters as for
            ``"times_roman"``).

    Returns:
        A pandas DataFrame, one row per character (whitespace is left out),
        in the words' order: ``char``; ``x``, ``y``, ``width``, ``height``
        (its box); ``word_index`` (the word's position in ``words``),
        ``line_index`` and ``region_index`` (as the words give them);
        ``ssu_id`` (a positive int per SSU, first seen first), ``ssu_label``
        (the SSU as the source names it) and ``ssu_class``; and
        ``char_order``. Pass it to :meth:`GroundTruthChars.from_char_table`
        for the scores.

    Raises:
        ValueError: When a word has no SSU and no region to take one from.
    """
    import pandas as pd

    if not isinstance(words, TextRegions):
        words = TextRegions.from_dataframe(words)
    if isinstance(widths, str):
        if widths not in ("times_roman", "uniform"):
            raise ValueError(f"widths must be 'times_roman', 'uniform' or a dict, got {widths!r}")
        table: Optional[Dict[str, float]] = TIMES_ROMAN_WIDTHS if widths == "times_roman" else None
    else:
        table = {**TIMES_ROMAN_WIDTHS, **widths}

    n = len(words)
    region = words.region_index or [None] * n
    line = words.line_index or [None] * n
    if regions is not None:
        if words.region_index is None:
            raise ValueError("regions given, but the words have no region_index to find theirs by")
        ssu_src = [regions.ssu_ids[r] if r is not None and regions.ssu_ids is not None else None for r in region]
        cls_src = [regions.labels[r] if r is not None and regions.labels is not None else None for r in region]
    else:
        ssu_src = list(words.ssu_ids) if words.ssu_ids is not None else [None] * n
        cls_src = list(words.labels) if words.labels is not None else [None] * n

    rows: List[Dict[str, Any]] = []
    ssu_ids: Dict[Hashable, int] = {}
    fallback = 0
    for j, (poly, text) in enumerate(zip(words.polygons, words.texts)):
        chars = [c for c in text if not c.isspace()]
        if not chars:
            continue
        label = ssu_src[j]
        if label is None:
            if region[j] is None:
                raise ValueError(f"word {j} ({text!r}) has no SSU and no region to take one from")
            fallback += 1
        key: Hashable = label if label is not None else ("region", region[j])
        ssu = ssu_ids.setdefault(key, len(ssu_ids) + 1)
        x0, y0 = poly.min(axis=0)
        x1, y1 = poly.max(axis=0)
        w = [1.0 if table is None else _width(c, table) for c in chars]
        edges = x0 + (x1 - x0) * np.concatenate([[0.0], np.cumsum(w)]) / sum(w)
        for k, c in enumerate(chars):
            rows.append({"char": c, "x": float(edges[k]), "y": float(y0),
                         "width": float(edges[k + 1] - edges[k]), "height": float(y1 - y0),
                         "word_index": j, "line_index": line[j], "region_index": region[j],
                         "ssu_id": ssu, "ssu_label": label, "ssu_class": cls_src[j]})
    if fallback:
        warnings.warn(f"{fallback} words have no SSU, so each of their regions is its own SSU",
                      UserWarning, stacklevel=2)
    out = pd.DataFrame(rows, columns=CHAR_COLUMNS[:-1])
    out["char_order"] = np.arange(len(out))
    return out


__all__ = ["words_to_chars", "TIMES_ROMAN_WIDTHS"]
