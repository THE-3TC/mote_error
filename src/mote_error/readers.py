"""Readers for PAGE XML and ALTO XML, the two standard OCR/layout formats,
for METS documents that link ALTO pages into articles, and for DocLang.

Both formats hold regions and their text together, so one file gives the
predicted regions for :func:`~mote_error.mote` and the per-region OCR strings
for :func:`~mote_error.cev`, already paired::

    page = read_alto("page_0001.xml")
    preds = page.to_predictions()
    print(mote(gt, preds))
    print(cev(gt_text, page.texts, preds=preds))

The same reader on a ground-truth file gives a :class:`GroundTruth` through
:meth:`TextRegions.to_ground_truth`, and the page text through
:attr:`TextRegions.text`.

``level`` chooses which element counts as one region:

========  ======================  ===========
level     PAGE                    ALTO
========  ======================  ===========
region    ``TextRegion``          ``TextBlock``
line      ``TextLine``            ``TextLine``
word      ``Word``                ``String``
========  ======================  ===========

Non-text regions (images, graphics, charts, tables' frames, ...) are read
too, at ``level="region"``, since they are part of the layout: a layout that
ignores them is not the page's layout. Each has empty text and is always its
own SSU. Separators and noise are not read: they are not content. Pass
``text_only=True`` for text regions alone.

A table is one region, and so one SSU, whatever its cells: its box is the
table's and its text is the table as CSV, a merged cell's text in its first
position. :attr:`TextRegions.is_table` marks tables. The cell structure is
read only to lay out that text; for table structure itself, use the
format's own tools.

Ground truth needs SSU ids. Files that state them in the conventions the
writers use (PAGE ``<Label type="ssu">``, ALTO tags with ``TYPE="ssu"``)
fill :attr:`TextRegions.ssu_ids`. Others can be read by hand
(``page.custom("structure", "id")`` or ``page.attribute("SSU")`` for files
from the legacy taggers), or inferred from the file's classes and reading
order with :func:`~mote_error.tag_ssus`.
"""

from __future__ import annotations

import csv
import io
import re
import warnings
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Hashable, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np


from mote_error.inputs import (
    GroundTruth,
    ImageSize,
    Predictions,
    _check_image_size,
)

Polygon = np.ndarray  # (K, 2) pixel points

LEVELS = ("region", "line", "word")


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TextRegions:
    """Regions and their text: one page from a file reader or a dataframe.

    Attributes:
        polygons: One ``(K, 2)`` pixel polygon per region (a rectangle for
            ALTO and for rectangular PAGE regions).
        texts: The text of each region, in the same order. Lines are joined
            with newlines and words with spaces.
        image_size: ``(width, height)`` of the pixel frame, if the file
            records it or it was given.
        ids: Each region's ``id`` / ``ID`` attribute.
        labels: Each region's class: the PAGE ``type`` (region level only;
            for ``type="other"`` or none, a ``custom`` ``structure`` type),
            for ALTO the ``LABEL`` of the tag its ``TAGREFS`` points to, or
            for METS the ``TYPE`` of the logical ``div`` listing it. None
            when the file gives no classes.
        attributes: Each region's raw XML attributes.
        level: The ``level`` the file was read at.
        reading_order: Groups of region indices, each in reading order, from
            PAGE's ``<ReadingOrder>`` (region level only) or METS articles
            (one group each). No SSU crosses a group. None means the file
            has none, so document order is all there is.
        source_format: ``"page"``, ``"alto"``, ``"mets"``, ``"doclang"`` or
            ``"dataframe"``.
        is_text: Whether each region holds text. Non-text regions (images,
            graphics, ...) have empty text and are always their own SSU.
            None means every region is text.
        ssu_ids: Each region's SSU, when the source states them: a PAGE
            ``<Labels><Label type="ssu" value="X"/></Labels>``, an ALTO
            ``TAGREFS`` tag with ``TYPE="ssu"``, or a dataframe's ``ssu_id``
            column. :meth:`to_ground_truth` uses them
            by default. None when the source states none.
        is_table: Whether each region is a table (a PAGE ``TableRegion``, a
            DocLang ``<table>``, a dataframe's ``is_table``). A table's text
            is the table as CSV, and it is always its own SSU. None when no
            region is a table.
        region_index: At line and word level, the region holding each
            element: its position in the same file read at
            ``level="region"`` (with the same ``text_only``). None for an
            element in no region, and None altogether at region level or
            when the source does not nest. :func:`~mote_error.write_alto`
            uses it to put words back in their blocks, and
            :func:`~mote_error.words_to_chars` to give each word its region's
            SSU and class.
        line_index: At word level, the line holding each word: its position
            in the same file read at ``level="line"``. None as for
            ``region_index``.
    """

    polygons: List[Polygon]
    texts: List[str]
    image_size: Optional[ImageSize]
    ids: List[Optional[str]]
    labels: Optional[List[Optional[str]]]
    attributes: List[Dict[str, str]]
    level: str
    reading_order: Optional[List[List[int]]] = None
    source_format: str = "page"
    is_text: Optional[List[bool]] = None
    ssu_ids: Optional[List[Optional[Hashable]]] = None
    is_table: Optional[List[bool]] = None
    region_index: Optional[List[Optional[int]]] = None
    line_index: Optional[List[Optional[int]]] = None

    def __len__(self) -> int:
        return len(self.texts)

    def __repr__(self) -> str:
        return (f"TextRegions({len(self)} {self.level}s, {sum(map(len, self.texts))} characters, "
                f"image_size={self.image_size})")

    @property
    def text(self) -> str:
        """The page's text: every region's text, one region per line (empty ones left out)."""
        return "\n".join(t for t in self.texts if t)

    def _boxes(self) -> Optional[np.ndarray]:
        """``(N, 4)`` xywh if every polygon is an axis-aligned rectangle, else None."""
        boxes = []
        for p in self.polygons:
            box = _rectangle(p)
            if box is None:
                return None
            boxes.append(box)
        return np.array(boxes, dtype=np.float64).reshape(-1, 4)

    def to_predictions(self) -> Predictions:
        """The regions as :class:`Predictions`, in the same order as :attr:`texts`.

        Rectangular regions become boxes, so :func:`~mote_error.mote` can use
        its exact box route; other shapes stay polygons.
        """
        labels = self.labels if self.labels is not None and all(l is not None for l in self.labels) else None
        boxes = self._boxes()
        if boxes is not None:
            return Predictions.from_boxes(boxes, "xywh", image_size=self.image_size, labels=labels)
        return Predictions.from_polygons(self.polygons, image_size=self.image_size, labels=labels)

    def to_ground_truth(
        self,
        ssu_ids: Union[Sequence[Optional[Hashable]], str, None] = None,
        *,
        image_size: Optional[ImageSize] = None,
    ) -> GroundTruth:
        """The regions as a :class:`GroundTruth`.

        Args:
            ssu_ids: The SSU of each region. Any labels work (strings or
                ints); regions sharing a label share an SSU. Regions whose
                label is None each become their own SSU, with a warning. Get
                them from :func:`~mote_error.tag_ssus`, or from the file with
                :meth:`custom` or :meth:`attribute`. Without ``ssu_ids`` the
                source's own :attr:`ssu_ids` are used; if it has none, each
                region is its own SSU and a warning is given. Pass
                ``"per_region"`` to choose that deliberately.
            image_size: ``(width, height)``, if the file does not record it.
        """
        size = image_size if image_size is not None else self.image_size
        if size is None:
            raise ValueError("this file does not record the image size; pass image_size=(width, height)")
        size = _check_image_size(size)
        if ssu_ids is None:
            ssu_ids = self.ssu_ids
        if ssu_ids is not None and not isinstance(ssu_ids, str):
            ssu_ids = _label_ids(list(ssu_ids), len(self))
        labels = self.labels if self.labels is not None and all(l is not None for l in self.labels) else None
        if labels is not None and ssu_ids is not None and not isinstance(ssu_ids, str):
            seen: Dict[int, str] = {}
            for sid, lab in zip(ssu_ids, labels):
                if seen.setdefault(sid, lab) != lab:
                    warnings.warn(
                        f"an SSU holds regions of different types ({seen[sid]!r} and {lab!r}), "
                        "so region types are not used as SSU classes; per-class MOTe is unavailable",
                        UserWarning, stacklevel=2)
                    labels = None
                    break
        boxes = self._boxes()
        if boxes is not None:
            return GroundTruth.from_boxes(boxes, "xywh", image_size=size, ssu_ids=ssu_ids, labels=labels)
        return GroundTruth.from_polygons(self.polygons, image_size=size, ssu_ids=ssu_ids, labels=labels)

    def attribute(self, name: str) -> List[Optional[str]]:
        """One XML attribute of each region, None where it is absent.

        For example ``page.attribute("SSU")`` for ALTO files whose TextLines
        carry an ``SSU`` attribute.
        """
        return [a.get(name) for a in self.attributes]

    def custom(self, key: str, field: str) -> List[Optional[str]]:
        """Read one value from each region's PAGE ``custom`` attribute.

        PAGE tools store extra data as ``custom="readingOrder {index:2;}
        structure {type:ssu; id:3;}"``; here ``page.custom("structure",
        "id")`` gives ``"3"`` for that region, and None for regions without
        it. A key can repeat (``structure {type:heading;} structure
        {type:ssu; id:3;}``): the first entry of that key that has the field
        is used.
        """
        out: List[Optional[str]] = []
        for a in self.attributes:
            entries = [f for k, f in _parse_custom(a.get("custom", "")) if k == key and field in f]
            out.append(entries[0][field] if entries else None)
        return out

    # -- DataFrames ---------------------------------------------------------

    @classmethod
    def from_dataframe(
        cls,
        df: Any,
        *,
        columns: Optional[Dict[str, str]] = None,
        image_size: Optional[ImageSize] = None,
        non_text_classes: Optional[Iterable[str]] = None,
    ) -> "TextRegions":
        """One page's regions from a pandas DataFrame, one row per region.

        The standard columns (all optional except the geometry and the image
        size) are:

        ===================================  =========================================
        ``filename``                         the page; at most one here (see
                                             :meth:`pages_from_dataframe`)
        ``image_width``, ``image_height``    the page size in pixels
        ``id``                               the region's id
        ``x``, ``y``, ``width``, ``height``  its box in pixels...
        ``polygon_points``                   ...or its polygon, ``"x,y x,y ..."``
                                             (used where present)
        ``text``                             its text (empty if missing)
        ``class``                            its class
        ``ssu_id``                           its SSU
        ``is_text``                          False for images, graphics, ...
                                             (or use ``non_text_classes``)
        ``confidence``                       a prediction score
        ``is_table``                         True for tables, whose text is
                                             the table as CSV
        ``region_index``, ``line_index``     for words or lines: the position of
                                             the region (and line) holding each,
                                             see :attr:`region_index`
        ===================================  =========================================

        Rows are taken in reading order. :meth:`to_dataframe` writes the same
        columns, so the two round-trip. A frame with ``region_index`` holds
        words (with ``line_index`` too) or lines, and :attr:`level` says so.

        Args:
            df: The DataFrame.
            columns: Your names for any standard columns, e.g.
                ``{"text": "gt_text", "filename": "page_id"}``.
            image_size: ``(width, height)``, if the frame has no
                ``image_width`` / ``image_height`` columns.
            non_text_classes: The classes that are not text (images,
                graphics, ...), when the frame has no ``is_text`` column,
                e.g. ``{"figure", "photo"}``. Class names are never guessed:
                without either, every region is text.
        """
        col = _df_columns(df, columns)
        if non_text_classes is not None and col["is_text"] is not None:
            raise ValueError("give non-text regions by the is_text column or by non_text_classes, not both")
        non_text = set([non_text_classes] if isinstance(non_text_classes, str) else non_text_classes or ())
        if col["filename"] is not None and df[col["filename"]].nunique() > 1:
            raise ValueError(
                f"the frame holds {df[col['filename']].nunique()} pages ({col['filename']!r} column); "
                "use TextRegions.pages_from_dataframe() to read one TextRegions per page")
        size = image_size
        if size is None and col["image_width"] is not None and col["image_height"] is not None and len(df):
            sizes = df[[col["image_width"], col["image_height"]]].dropna().drop_duplicates()
            if len(sizes) > 1:
                raise ValueError("the rows disagree on the image size; pass image_size=(width, height)")
            if len(sizes):  # an empty column (a frame from regions without a size) gives none
                size = (int(sizes.iloc[0, 0]), int(sizes.iloc[0, 1]))
        if size is not None:
            size = _check_image_size(size)

        polys: List[Polygon] = []
        for i, r in enumerate(df.to_dict("records")):
            pts = r.get(col["polygon_points"]) if col["polygon_points"] else None
            if isinstance(pts, str) and pts.strip():
                nums = [float(v) for v in _NUMBER_RE.findall(pts)]
                if len(nums) < 6 or len(nums) % 2:
                    raise ValueError(f"row {i}: polygon_points needs at least 3 x,y pairs, got {pts!r}")
                polys.append(np.array(nums, dtype=np.float64).reshape(-1, 2))
                continue
            box = [r.get(col[k]) if col[k] else None for k in ("x", "y", "width", "height")]
            if any(_missing(v) for v in box):
                raise ValueError(f"row {i} has neither polygon_points nor x, y, width and height")
            x, y, w, h = (float(v) for v in box)
            polys.append(np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float64))

        def column(name: str) -> List[Any]:
            if col[name] is None:
                return [None] * len(df)
            return [None if _missing(v) else v for v in df[col[name]].tolist()]

        texts = [str(t) if t is not None else "" for t in column("text")]
        is_table = [bool(v) for v in column("is_table")]
        labels: Optional[List[Optional[str]]] = [str(l) if l is not None else None for l in column("class")]
        if all(l is None for l in labels):  # type: ignore[union-attr]
            labels = None
        ssu = [_tidy_id(v) for v in column("ssu_id")]
        if col["is_text"] is not None:
            is_text = [True if v is None else bool(v) for v in column("is_text")]
        else:
            is_text = [l not in non_text for l in (labels or [None] * len(df))]
        attrs = [{} if c is None else {"confidence": str(c)} for c in column("confidence")]
        parent = {k: [None if v is None else int(v) for v in column(k)] for k in ("region_index", "line_index")}
        parent = {k: (v if any(x is not None for x in v) else None) for k, v in parent.items()}
        return cls(
            polygons=polys, texts=texts, image_size=size,
            ids=[None if v is None else str(_tidy_id(v)) for v in column("id")],
            labels=labels, attributes=attrs, reading_order=None,
            level="region" if parent["region_index"] is None else ("word" if parent["line_index"] is not None else "line"),
            source_format="dataframe", is_text=is_text,
            ssu_ids=ssu if any(v is not None for v in ssu) else None,
            is_table=is_table if any(is_table) else None,
            region_index=parent["region_index"], line_index=parent["line_index"],
        )

    @classmethod
    def pages_from_dataframe(
        cls,
        df: Any,
        *,
        columns: Optional[Dict[str, str]] = None,
        image_sizes: Optional[Dict[str, ImageSize]] = None,
        non_text_classes: Optional[Iterable[str]] = None,
    ) -> Dict[str, "TextRegions"]:
        """Every page of a DataFrame, as ``{filename: TextRegions}`` in first-seen order.

        Arguments are as for :meth:`from_dataframe`; ``image_sizes`` maps a
        filename to its ``(width, height)`` when the frame has no size
        columns.
        """
        col = _df_columns(df, columns)
        if col["filename"] is None:
            name = (columns or {}).get("filename", "filename")
            raise ValueError(f"no {name!r} column to split pages by; for one page use from_dataframe()")
        out: Dict[str, TextRegions] = {}
        for name, rows in df.groupby(col["filename"], sort=False):
            size = (image_sizes or {}).get(name)
            out[name] = cls.from_dataframe(rows, columns=columns, image_size=size,
                                           non_text_classes=non_text_classes)
        return out

    def to_dataframe(
        self,
        *,
        filename: Optional[str] = None,
        ssu_ids: Optional[Sequence[Optional[Hashable]]] = None,
    ) -> Any:
        """The regions as a pandas DataFrame, one row per region, in order.

        Columns are the standard ones of :meth:`from_dataframe`; ``x``,
        ``y``, ``width``, ``height`` give each region's bounding box and
        ``polygon_points`` its exact shape; ``region_index`` and
        ``line_index`` are there when the regions have them. Concatenate pages with
        ``pd.concat([page.to_dataframe(filename=name) for ...])``.

        Args:
            filename: Added as a ``filename`` column, to tell pages apart.
            ssu_ids: The SSU of each region; defaults to :attr:`ssu_ids`.
        """
        import pandas as pd

        ssu = list(ssu_ids) if ssu_ids is not None else self.ssu_ids
        if ssu is not None and len(ssu) != len(self):
            raise ValueError(f"got {len(ssu)} ssu_ids for {len(self)} regions")
        w, h = self.image_size if self.image_size is not None else (None, None)
        rows = []
        for i, poly in enumerate(self.polygons):
            x0, y0 = poly.min(axis=0)
            x1, y1 = poly.max(axis=0)
            rows.append({
                **({"filename": filename} if filename is not None else {}),
                "image_width": w, "image_height": h,
                "id": self.ids[i],
                "x": float(x0), "y": float(y0), "width": float(x1 - x0), "height": float(y1 - y0),
                "polygon_points": " ".join(f"{px:g},{py:g}" for px, py in poly),
                "text": self.texts[i],
                "class": self.labels[i] if self.labels is not None else None,
                "ssu_id": ssu[i] if ssu is not None else None,
                "is_text": self.is_text[i] if self.is_text is not None else True,
                "confidence": _to_float(self.attributes[i].get("confidence")),
                "is_table": self.is_table[i] if self.is_table is not None else False,
                "region_index": self.region_index[i] if self.region_index is not None else None,
                "line_index": self.line_index[i] if self.line_index is not None else None,
            })
        cols = [c for c in _DF_COLUMNS[1:]
                if c not in ("region_index", "line_index") or getattr(self, c) is not None]
        return pd.DataFrame(rows, columns=(["filename"] if filename is not None else []) + cols)


def _label_ids(labels: List[Optional[Hashable]], n: int) -> List[int]:
    """Map arbitrary SSU labels to positive ints, first seen first; None -> its own id."""
    if len(labels) != n:
        raise ValueError(f"got {len(labels)} ssu_ids for {n} regions")
    ids: Dict[Hashable, int] = {}
    out: List[int] = []
    n_none = 0
    for lab in labels:
        if lab is None:
            n_none += 1
            out.append(-1)
        else:
            out.append(ids.setdefault(lab, len(ids) + 1))
    if n_none:
        warnings.warn(f"{n_none} regions have no SSU id; each becomes its own SSU",
                      UserWarning, stacklevel=3)
        nxt = len(ids) + 1
        for i, v in enumerate(out):
            if v == -1:
                out[i] = nxt
                nxt += 1
    return out


_DF_COLUMNS = ["filename", "image_width", "image_height", "id", "x", "y", "width", "height",
               "polygon_points", "text", "class", "ssu_id", "is_text", "is_table", "confidence",
               "region_index", "line_index"]


def _df_columns(df: Any, columns: Optional[Dict[str, str]]) -> Dict[str, Optional[str]]:
    """Standard column -> the frame's column for it, or None when the frame lacks it."""
    names = {**{c: c for c in _DF_COLUMNS}, **(columns or {})}
    unknown = set(columns or {}) - set(_DF_COLUMNS)
    if unknown:
        raise ValueError(f"unknown standard columns {sorted(unknown)}; they are {_DF_COLUMNS}")
    return {c: (names[c] if names[c] in df.columns else None) for c in _DF_COLUMNS}


def _missing(v: Any) -> bool:
    if v is None:
        return True
    try:
        return bool(np.isnan(v))
    except (TypeError, ValueError):
        return False


def _tidy_id(v: Any) -> Any:
    """``1.0`` -> ``1``: CSV readers turn integer ids into floats when a column has gaps."""
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return int(v)
    if isinstance(v, np.integer):
        return int(v)
    return v


def _to_float(v: Optional[str]) -> Optional[float]:
    try:
        return float(v) if v is not None else None
    except ValueError:
        return None


_CUSTOM_RE = re.compile(r"([\w-]+)\s*\{([^}]*)\}")


_CUSTOM_ESCAPE = re.compile(r"\\u([0-9a-fA-F]{4})")


def _parse_custom(custom: str) -> List[Tuple[str, Dict[str, str]]]:
    """``(key, fields)`` per entry, in order; repeated keys stay separate.

    Values may escape characters the syntax reserves as ``\\uXXXX`` (as
    Transkribus and :func:`~mote_error.write_page_xml` write them); they
    are decoded.
    """
    out: List[Tuple[str, Dict[str, str]]] = []
    for key, body in _CUSTOM_RE.findall(custom or ""):
        fields: Dict[str, str] = {}
        for part in body.split(";"):
            if ":" in part:
                k, v = part.split(":", 1)
                fields[k.strip()] = _CUSTOM_ESCAPE.sub(lambda m: chr(int(m.group(1), 16)), v.strip())
        out.append((key, fields))
    return out


def _rectangle(poly: Polygon) -> Optional[Tuple[float, float, float, float]]:
    """xywh if the polygon is an axis-aligned rectangle, else None."""
    pts = {(float(x), float(y)) for x, y in poly}
    xs = {p[0] for p in pts}
    ys = {p[1] for p in pts}
    if len(pts) == 4 and len(xs) == 2 and len(ys) == 2:
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        return x0, y0, x1 - x0, y1 - y0
    return None


# ---------------------------------------------------------------------------
# XML helpers
# ---------------------------------------------------------------------------


def _local(tag: str) -> str:
    """Tag name without its namespace, so any PAGE or ALTO version parses."""
    return tag.rsplit("}", 1)[-1]


def _children(el: ET.Element, name: str) -> List[ET.Element]:
    return [c for c in el if _local(c.tag) == name]


def _child(el: ET.Element, name: str) -> Optional[ET.Element]:
    for c in el:
        if _local(c.tag) == name:
            return c
    return None


def _iter(el: ET.Element, name: str) -> List[ET.Element]:
    return [e for e in el.iter() if _local(e.tag) == name]


def _parse(source: Union[str, Path]) -> ET.Element:
    if isinstance(source, str) and source.lstrip().startswith("<"):
        return ET.fromstring(source)
    return ET.parse(source).getroot()


def _check_level(level: str) -> None:
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}, got {level!r}")


def _rescale(polys: List[Polygon], sx: float, sy: float) -> List[Polygon]:
    if sx == 1 and sy == 1:
        return polys
    return [p * np.array([sx, sy]) for p in polys]


# ---------------------------------------------------------------------------
# PAGE XML
# ---------------------------------------------------------------------------

_PAGE_ELEMENT = {"region": "TextRegion", "line": "TextLine", "word": "Word"}
# Non-text regions read at region level, and their class. Separators and noise are not content.
_PAGE_NON_TEXT = {
    "ImageRegion": "image", "LineDrawingRegion": "line_drawing", "GraphicRegion": "graphic",
    "TableRegion": "table", "ChartRegion": "chart", "MapRegion": "map", "ChemRegion": "chem",
    "MathsRegion": "maths", "MusicRegion": "music", "AdvertRegion": "advert",
    "UnknownRegion": "unknown", "CustomRegion": "custom",
}
# Each element's text comes from its children when they have any, joined with this
_PAGE_CHILD = {"TextRegion": ("TextLine", "\n"), "TableCell": ("TextLine", "\n"),
               "TextLine": ("Word", " "), "Word": ("Glyph", "")}


def _page_points(el: ET.Element) -> Optional[Polygon]:
    coords = _child(el, "Coords")
    if coords is None:
        return None
    points = coords.get("points")
    if points:  # PAGE 2013 onwards: points="x1,y1 x2,y2 ..."
        pts = [tuple(float(v) for v in p.split(",")) for p in points.split()]
    else:  # PAGE 2010: <Point x= y=/> children
        pts = [(float(p.get("x")), float(p.get("y"))) for p in _children(coords, "Point")]
    if len(pts) < 3:
        return None
    return np.array(pts, dtype=np.float64)


def _text_equiv(el: ET.Element, reading: Union[str, int]) -> str:
    """The chosen TextEquiv of an element: best confidence, else index 1, else the first."""
    equivs = _children(el, "TextEquiv")
    if not equivs:
        return ""
    if reading == "best":
        with_conf = [e for e in equivs if e.get("conf") is not None]
        if with_conf:
            chosen = max(with_conf, key=lambda e: float(e.get("conf")))
        else:
            chosen = next((e for e in equivs if e.get("index") == "1"), equivs[0])
    else:
        chosen = next((e for e in equivs if e.get("index") == str(reading)), None)
        if chosen is None:
            return ""
    unicode = _child(chosen, "Unicode")
    return (unicode.text or "") if unicode is not None else ""


def _page_text(el: ET.Element, reading: Union[str, int]) -> str:
    """Text from the finest level present below ``el``, else ``el``'s own TextEquiv."""
    below = _PAGE_CHILD.get(_local(el.tag))
    if below is not None:
        name, sep = below
        parts = [_page_text(c, reading) for c in _children(el, name)]
        parts = [p for p in parts if p]
        if parts:
            return sep.join(parts)
    return _text_equiv(el, reading)


def _page_reading_order(page: ET.Element, ids: List[Optional[str]]) -> Optional[List[List[int]]]:
    """The groups of the ``<ReadingOrder>`` that list regions, as region indices.

    An ordered group's regions are in its ``index`` order. An unordered
    group (an advert's lines, say) states no order, so its regions are in
    the order the file lists the regions themselves, as for a file with no
    reading order. A group's nested groups are groups of their own. Regions
    the reading order does not reach are in no group.
    """
    ro = _child(page, "ReadingOrder")
    if ro is None:
        return None
    index = {rid: i for i, rid in enumerate(ids) if rid is not None}
    groups = []
    for group in ro.iter():
        name = _local(group.tag)
        if name in ("OrderedGroup", "OrderedGroupIndexed"):
            refs = sorted(_children(group, "RegionRefIndexed"), key=lambda r: int(r.get("index", 0)))
            members = [index[r.get("regionRef")] for r in refs if r.get("regionRef") in index]
        elif name in ("UnorderedGroup", "UnorderedGroupIndexed"):
            refs = _children(group, "RegionRef")
            members = sorted({index[r.get("regionRef")] for r in refs if r.get("regionRef") in index})
        else:
            continue
        if members:
            groups.append(members)
    return groups


def _page_structure(el: ET.Element) -> Optional[str]:
    """A region's class from a ``custom="structure {type:...}"`` entry, as Transkribus writes.

    ``type:ssu`` (written by the legacy SSU taggers to hold an SSU id) is not a class.
    """
    for key, fields in _parse_custom(el.get("custom", "")):
        if key == "structure" and fields.get("type") not in (None, "ssu"):
            return fields["type"]
    return None


def _page_ssu(el: ET.Element) -> Optional[str]:
    """A region's SSU from its ``<Labels><Label type="ssu" value="X"/></Labels>``."""
    for labels in _children(el, "Labels"):
        for label in _children(labels, "Label"):
            if label.get("type") == "ssu" and label.get("value") is not None:
                return label.get("value")
    return None


def _csv(cells: List[Tuple[int, int, int, int, str]]) -> Optional[str]:
    """Cells ``(row, col, row_span, col_span, text)`` as CSV, a merged cell's text in its
    first position; "" when every cell is empty, None when cells overlap."""
    taken: set = set()
    for r, c, rs, cs, _ in cells:
        span = {(r + i, c + j) for i in range(rs) for j in range(cs)}
        if span & taken:
            return None
        taken |= span
    if not any(t for *_, t in cells):
        return ""
    grid = [[""] * max(c + cs for _, c, _, cs, _ in cells) for _ in range(max(r + rs for r, _, rs, _, _ in cells))]
    for r, c, _, _, t in cells:
        grid[r][c] = t
    out = io.StringIO()
    csv.writer(out, lineterminator="\n").writerows(grid)
    return out.getvalue().rstrip("\n")


def _page_table(el: ET.Element, reading: Union[str, int]) -> str:
    """A ``TableRegion``'s text: its cells as CSV.

    Cells are its ``TextRegion``\\ s with a ``<Roles><TableCellRole>``
    (PAGE 2019), or Transkribus ``TableCell``\\ s (``row``, ``col``,
    ``rowSpan``, ``colSpan``). If any cell has no position, the layout is
    unknown: the text is the cells' texts, one per line.
    """
    cells: List[Tuple[int, int, int, int, str]] = []
    plain: List[str] = []
    known = True
    for c in el:
        name = _local(c.tag)
        if name not in ("TextRegion", "TableCell"):
            continue
        text = _page_text(c, reading)
        plain.append(text)
        if name == "TableCell":
            pos = (c.get("row"), c.get("col"), c.get("rowSpan"), c.get("colSpan"))
        else:
            roles = _child(c, "Roles")
            role = _child(roles, "TableCellRole") if roles is not None else None
            pos = (None,) * 4 if role is None else (role.get("rowIndex"), role.get("columnIndex"),
                                                   role.get("rowSpan"), role.get("colSpan"))
        if pos[0] is None or pos[1] is None:
            known = False
            continue
        cells.append((int(pos[0]), int(pos[1]), int(pos[2] or 1), int(pos[3] or 1), text))
    table = _csv(cells) if plain and known else None
    return table if table is not None else "\n".join(t for t in plain if t)


def read_page_xml(
    source: Union[str, Path],
    *,
    level: str = "region",
    reading: Union[str, int] = "best",
    image_size: Optional[ImageSize] = None,
    text_only: bool = False,
) -> TextRegions:
    """Read the regions of a PAGE XML file (any version from 2010).

    Classes are each ``TextRegion``'s ``type``; where that is ``"other"`` or
    missing, a ``custom="structure {type:...}"`` entry (as Transkribus
    writes) is used. SSU ids written as ``<Labels><Label type="ssu"
    value="X"/></Labels>`` (as :func:`~mote_error.write_page_xml` writes)
    fill :attr:`TextRegions.ssu_ids`.

    At ``level="region"`` the non-text regions are read too: images,
    graphics, line drawings, charts, maps, tables, maths, chemistry, music,
    adverts and unknown regions. Their class is the region kind
    (``"image"``, ``"table"``, ...; the file's ``type`` subtype stays in
    :meth:`TextRegions.attribute`), and their text is empty unless they have
    a ``TextEquiv``. Separators and noise are not read. A ``TableRegion``
    is one region, its text its cells as CSV (see
    :attr:`TextRegions.is_table`); any other region holding regions gives
    way to them, so no area counts twice.

    Args:
        source: Path to the file, or its contents as a string.
        level: ``"region"`` (``TextRegion``), ``"line"`` (``TextLine``) or
            ``"word"`` (``Word``).
        reading: Which ``TextEquiv`` to take when there are several:
            ``"best"`` (highest ``conf``, else ``index="1"``, else the first),
            or a specific ``index``. Elements without that index have no text.
        image_size: ``(width, height)`` to rescale the coordinates to, if the
            image you will use differs from the one the file describes.
        text_only: Read ``TextRegion``s only, leaving out non-text regions
            (as the HNLA2013 experiments did).

    Returns:
        :class:`TextRegions`. Each region's text comes from the finest level
        the file has text for (glyphs, words, then lines), falling back to
        the region's own ``TextEquiv``.
    """
    _check_level(level)
    root = _parse(source)
    pages = _iter(root, "Page")
    if not pages:
        raise ValueError("no <Page> element found; is this a PAGE XML file?")
    page = pages[0]
    file_size = None
    if page.get("imageWidth") and page.get("imageHeight"):
        file_size = (int(float(page.get("imageWidth"))), int(float(page.get("imageHeight"))))

    is_region = level == "region"
    polys, texts, ids, labels, attrs, is_text, ssu, tables = [], [], [], [], [], [], [], []
    skipped: Dict[str, int] = {}
    kept = _page_elements(page, level, reading, text_only, skipped)
    for el in kept:
        name = _local(el.tag)
        text = _page_table(el, reading) if name == "TableRegion" else None
        text_el = name not in _PAGE_NON_TEXT or bool(text)
        poly = _page_points(el)
        polys.append(poly)
        tables.append(name == "TableRegion")
        if text is None:
            text = _page_text(el, reading) if name not in _PAGE_NON_TEXT else _text_equiv(el, reading)
        texts.append(text)
        ids.append(el.get("id"))
        structure, ssu_id = _page_structure(el), _page_ssu(el)
        if name not in _PAGE_NON_TEXT:
            typ = el.get("type")
            labels.append(typ if typ and typ != "other" else (structure or typ))
        else:
            labels.append(structure or _PAGE_NON_TEXT[name])
        attrs.append(dict(el.attrib))
        is_text.append(text_el)
        ssu.append(ssu_id)
    if skipped:
        counts = ", ".join(f"{n} {name}" for name, n in skipped.items())
        warnings.warn(f"{counts} elements have no coordinates and were skipped", UserWarning, stacklevel=2)

    region_index = line_index = None
    if not is_region:
        region_index = _parent_index(_page_elements(page, "region", reading, text_only), kept)
        if level == "word":
            line_index = _parent_index(_page_elements(page, "line", reading, text_only), kept)

    size = file_size
    if image_size is not None:
        image_size = _check_image_size(image_size)
        if file_size is not None:
            polys = _rescale(polys, image_size[0] / file_size[0], image_size[1] / file_size[1])
        size = image_size
    return TextRegions(
        polygons=polys, texts=texts, image_size=size, ids=ids,
        labels=labels if is_region and any(l is not None for l in labels) else None,
        attributes=attrs, level=level,
        reading_order=_page_reading_order(page, ids) if is_region else None,
        source_format="page", is_text=is_text,
        ssu_ids=ssu if any(v is not None for v in ssu) else None,
        is_table=tables if any(tables) else None,
        region_index=region_index, line_index=line_index,
    )


def _page_elements(
    page: ET.Element,
    level: str,
    reading: Union[str, int],
    text_only: bool,
    skipped: Optional[Dict[str, int]] = None,
) -> List[ET.Element]:
    """The elements :func:`read_page_xml` reads at ``level``, in document order;
    ``skipped`` counts, by element name, those left out for having no coordinates."""
    is_region = level == "region"
    names = {_PAGE_ELEMENT[level]}
    if is_region:  # tables even when text_only: a table of text is text
        names |= set(_PAGE_NON_TEXT) if not text_only else {"TableRegion"}
    elements = [e for e in page.iter() if _local(e.tag) in names]
    if is_region:
        # A table is one region, its contents its cells; other nested regions would count
        # their area twice, so the innermost is kept
        inside = {id(d) for e in elements if _local(e.tag) == "TableRegion" for d in e.iter() if d is not e}
        elements = [e for e in elements if id(e) not in inside and (
            _local(e.tag) == "TableRegion" or not any(_local(d.tag) in names for d in e.iter() if d is not e))]
    out = []
    for el in elements:
        name = _local(el.tag)
        if text_only and name in _PAGE_NON_TEXT and not (name == "TableRegion" and _page_table(el, reading)):
            continue
        if _page_points(el) is None:
            if skipped is not None:
                skipped[name] = skipped.get(name, 0) + 1
            continue
        out.append(el)
    return out


# ---------------------------------------------------------------------------
# ALTO XML
# ---------------------------------------------------------------------------

_ALTO_ELEMENT = {"region": "TextBlock", "line": "TextLine", "word": "String"}
# Non-text blocks read at region level, and their class when no TAGREFS gives one
# GraphicalElement is not here: ALTO defines it as "a graphic used to separate blocks",
# a separator, and separators are not content (as PAGE SeparatorRegions are not read)
_ALTO_NON_TEXT = {"Illustration": "illustration"}
_UNITS_PER_INCH = {"mm10": 254.0, "inch1200": 1200.0}


def _alto_box(el: ET.Element) -> Optional[Tuple[float, float, float, float]]:
    try:
        return tuple(float(el.get(k)) for k in ("HPOS", "VPOS", "WIDTH", "HEIGHT"))  # type: ignore[return-value]
    except (TypeError, ValueError):
        return None


def _alto_line_text(line: ET.Element) -> str:
    words: List[str] = []
    for c in line:
        name = _local(c.tag)
        if name == "String":
            words.append(c.get("CONTENT", ""))
        elif name == "HYP" and words:
            words[-1] += c.get("CONTENT", "")
    return " ".join(w for w in words if w)


def _alto_text(el: ET.Element) -> str:
    name = _local(el.tag)
    if name == "String":
        return el.get("CONTENT", "")
    if name == "TextLine":
        return _alto_line_text(el)
    return "\n".join(t for t in (_alto_line_text(l) for l in _iter(el, "TextLine")) if t)


_ALTO_CLASS_TAGS = ("LayoutTag", "StructureTag", "OtherTag")
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _alto_shape(el: ET.Element) -> Optional[Polygon]:
    """The ``<Shape><Polygon POINTS=...>`` of an element, in file units."""
    shape = _child(el, "Shape")
    poly = _child(shape, "Polygon") if shape is not None else None
    if poly is None:
        return None
    nums = [float(v) for v in _NUMBER_RE.findall(poly.get("POINTS", ""))]
    if len(nums) < 6 or len(nums) % 2:
        return None
    return np.array(nums, dtype=np.float64).reshape(-1, 2)


def _alto_tags(root: ET.Element, ssu: bool = False) -> Dict[str, str]:
    """Tag ID -> LABEL for the tags that name a class (not named entities or roles),
    or with ``ssu`` for the tags with ``TYPE="ssu"``, which name an SSU instead."""
    out: Dict[str, str] = {}
    for tags in _iter(root, "Tags"):
        for tag in tags:
            if _local(tag.tag) in _ALTO_CLASS_TAGS and tag.get("ID") and tag.get("LABEL"):
                if ((tag.get("TYPE") or "").lower() == "ssu") == ssu:
                    out[tag.get("ID")] = tag.get("LABEL")
    return out


def _alto_label(el: ET.Element, tags: Dict[str, str]) -> Optional[str]:
    for ref in (el.get("TAGREFS") or "").split():
        if ref in tags:
            return tags[ref]
    return None


def _alto_root(source: Union[str, Path]) -> Tuple[ET.Element, str, List[ET.Element]]:
    root = _parse(source)
    unit_el = next(iter(_iter(root, "MeasurementUnit")), None)
    unit = (unit_el.text or "pixel").strip() if unit_el is not None else "pixel"
    if unit not in ("pixel", *_UNITS_PER_INCH):
        raise ValueError(f"unknown ALTO MeasurementUnit {unit!r}")
    pages = _iter(root, "Page")
    if not pages:
        raise ValueError("no <Page> element found; is this an ALTO file?")
    return root, unit, pages


def _alto_positioned(page: ET.Element, names: set) -> List[ET.Element]:
    """The elements of ``page`` named in ``names`` that have a position, in document order."""
    return [e for e in page.iter() if _local(e.tag) in names
            and (_alto_shape(e) is not None or _alto_box(e) is not None)]


def _parent_index(containers: List[ET.Element], elements: List[ET.Element]) -> List[Optional[int]]:
    """For each of ``elements``, the position in ``containers`` of the one holding it, or None."""
    owner: Dict[int, int] = {}
    for k, c in enumerate(containers):
        for d in c.iter():
            owner.setdefault(id(d), k)
    return [owner.get(id(e)) for e in elements]


def _read_alto_page(
    page: ET.Element,
    unit: str,
    tags: Dict[str, str],
    level: str,
    image_size: Optional[ImageSize],
    dpi: Optional[float],
    text_only: bool = False,
    elements: Optional[List[ET.Element]] = None,
    ssu_tags: Optional[Dict[str, str]] = None,
    parents: bool = True,
) -> TextRegions:
    """One ALTO page; ``elements``, if given, collects each region's element.
    ``parents`` fills ``region_index`` and ``line_index`` at line and word level."""
    page_dims = None
    if page.get("WIDTH") and page.get("HEIGHT"):
        page_dims = (float(page.get("WIDTH")), float(page.get("HEIGHT")))
    if image_size is not None:
        image_size = _check_image_size(image_size)

    # Scale from file units to pixels, and the resulting pixel frame
    if image_size is not None and page_dims is not None:
        sx, sy = image_size[0] / page_dims[0], image_size[1] / page_dims[1]
        size: Optional[ImageSize] = image_size
    elif unit == "pixel":
        sx = sy = 1.0
        size = image_size or (tuple(int(round(v)) for v in page_dims) if page_dims else None)  # type: ignore[assignment]
    elif dpi is not None:
        sx = sy = float(dpi) / _UNITS_PER_INCH[unit]
        size = image_size or (
            (int(round(page_dims[0] * sx)), int(round(page_dims[1] * sy))) if page_dims else None
        )
    else:
        raise ValueError(
            f"this ALTO file measures in {unit!r}, not pixels. Pass image_size=(width, height), "
            "the scanned image's size in pixels" + ("" if page_dims else ", or the scan's dpi")
        )

    if level == "region":
        # The schema puts every TextLine in a TextBlock, but some tools (pdfalto)
        # write them loose in the PrintSpace, where no region holds them
        lines = [e for e in page.iter() if _local(e.tag) == "TextLine"]
        in_blocks = {id(e) for b in page.iter() if _local(b.tag) == "TextBlock"
                     for e in b.iter() if _local(e.tag) == "TextLine"}
        loose = sum(id(e) not in in_blocks for e in lines)
        if loose and not in_blocks:
            raise ValueError(
                f"this ALTO page has {loose} TextLines but no TextBlocks, so it has no regions "
                "(pdfalto writes files like this). Read it with level='line'")
        if loose:
            warnings.warn(f"{loose} TextLines are outside any TextBlock and were left out; "
                          "read with level='line' to include them", UserWarning, stacklevel=3)

    names = {_ALTO_ELEMENT[level]}
    if level == "region" and not text_only:
        names |= set(_ALTO_NON_TEXT)
    polys, texts, ids, labels, attrs, is_text, ssu = [], [], [], [], [], [], []
    kept: List[ET.Element] = []
    skipped = 0
    for el in (e for e in page.iter() if _local(e.tag) in names):
        poly = _alto_shape(el)
        if poly is None:
            box = _alto_box(el)
            if box is None:
                skipped += 1
                continue
            x, y, w, h = box
            poly = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float64)
        polys.append(poly * np.array([sx, sy]))
        kept.append(el)
        if elements is not None:
            elements.append(el)
        name = _local(el.tag)
        text_el = name not in _ALTO_NON_TEXT
        texts.append(_alto_text(el) if text_el else "")
        ids.append(el.get("ID"))
        labels.append(_alto_label(el, tags) or (None if text_el else _ALTO_NON_TEXT[name]))
        attrs.append(dict(el.attrib))
        is_text.append(text_el)
        ssu.append(_alto_label(el, ssu_tags or {}))
    if skipped:
        warnings.warn(f"{skipped} {' / '.join(sorted(names))} elements have no position and were skipped",
                      UserWarning, stacklevel=3)
    region_index = line_index = None
    if parents and level != "region":
        blocks = {"TextBlock"} | (set() if text_only else set(_ALTO_NON_TEXT))
        region_index = _parent_index(_alto_positioned(page, blocks), kept)
        if level == "word":
            line_index = _parent_index(_alto_positioned(page, {"TextLine"}), kept)
    return TextRegions(
        polygons=polys, texts=texts, image_size=size, ids=ids,
        labels=labels if any(l is not None for l in labels) else None,
        attributes=attrs, level=level, reading_order=None, source_format="alto", is_text=is_text,
        ssu_ids=ssu if any(v is not None for v in ssu) else None,
        region_index=region_index, line_index=line_index,
    )


def read_alto(
    source: Union[str, Path],
    *,
    level: str = "region",
    page: Optional[int] = None,
    image_size: Optional[ImageSize] = None,
    dpi: Optional[float] = None,
    text_only: bool = False,
) -> TextRegions:
    """Read the regions of one page of an ALTO XML file (any version).

    Coordinates are converted to pixels. ALTO records its unit in
    ``<MeasurementUnit>``:

    - ``pixel`` (Tesseract, Kraken, eScriptorium): nothing extra is needed.
    - ``mm10`` or ``inch1200`` (common in older digitisation): pass
      ``image_size``, the scanned image's ``(width, height)`` in pixels; the
      scale comes from the ``<Page>`` dimensions. If the file has no
      ``<Page>`` dimensions, pass the scan's ``dpi`` instead.

    Each element's ``<Shape><Polygon>`` is used when present (tools such as
    Transkribus and eScriptorium write one for curved or warped lines),
    otherwise its ``HPOS``/``VPOS``/``WIDTH``/``HEIGHT`` rectangle. Classes
    come from ``TAGREFS``: the ``LABEL`` of the ``LayoutTag``,
    ``StructureTag`` or ``OtherTag`` it points to. A tag with
    ``TYPE="ssu"`` names the element's SSU instead (as
    :func:`~mote_error.write_alto` writes); these fill
    :attr:`TextRegions.ssu_ids`.

    At ``level="region"``, ``Illustration`` blocks are read too, with empty
    text. Their class is their ``TAGREFS`` label, else ``"illustration"``.
    ``GraphicalElement``\\ s are not read: ALTO defines them as separators
    (Tesseract writes its column and section rules as them).

    Args:
        source: Path to the file, or its contents as a string.
        level: ``"region"`` (``TextBlock``), ``"line"`` (``TextLine``) or
            ``"word"`` (``String``).
        page: Which ``<Page>`` to read, counting from 0. Needed only when the
            file holds several pages (Tesseract writes one ALTO file for a
            multi-page TIFF or PDF); :func:`read_alto_pages` reads them all.
        image_size: ``(width, height)`` in pixels of the image you will use.
            Required for physical units; for ``pixel`` files it rescales the
            coordinates when the image differs from the one described.
        dpi: The scan's resolution, used only for physical units when the
            ``<Page>`` dimensions are missing.
        text_only: Read text elements only, leaving out illustrations and
            graphical elements.

    Returns:
        :class:`TextRegions`. Text is each ``String``'s ``CONTENT``, with
        hyphenation (``HYP``) joined onto the word before it.
    """
    _check_level(level)
    root, unit, pages = _alto_root(source)
    if page is None:
        if len(pages) > 1:
            raise ValueError(
                f"this ALTO file holds {len(pages)} pages. Pass page=i (counting from 0) to read "
                "one, or use read_alto_pages() to read them all")
        page = 0
    if not 0 <= page < len(pages):
        raise ValueError(f"page={page} is out of range: this file holds {len(pages)} pages")
    return _read_alto_page(pages[page], unit, _alto_tags(root), level, image_size, dpi, text_only,
                           ssu_tags=_alto_tags(root, ssu=True))


def read_alto_pages(
    source: Union[str, Path],
    *,
    level: str = "region",
    image_sizes: Optional[Sequence[ImageSize]] = None,
    dpi: Optional[float] = None,
    text_only: bool = False,
) -> List[TextRegions]:
    """Read every page of an ALTO XML file, one :class:`TextRegions` each.

    Arguments are as for :func:`read_alto`, except that ``image_sizes`` gives
    one ``(width, height)`` per page, since each ``<Page>`` has its own size.
    """
    _check_level(level)
    root, unit, pages = _alto_root(source)
    if image_sizes is not None and len(image_sizes) != len(pages):
        raise ValueError(f"got {len(image_sizes)} image_sizes for {len(pages)} pages")
    tags, ssu_tags = _alto_tags(root), _alto_tags(root, ssu=True)
    return [
        _read_alto_page(p, unit, tags, level, image_sizes[i] if image_sizes is not None else None, dpi,
                        text_only, ssu_tags=ssu_tags)
        for i, p in enumerate(pages)
    ]


# ---------------------------------------------------------------------------
# METS (with ALTO)
# ---------------------------------------------------------------------------

_XLINK_HREF = "{http://www.w3.org/1999/xlink}href"
_ALTO_GROUPS = {"alto", "text", "fulltext", "ocr"}


def _mets_alto_files(root: ET.Element, base: Path) -> Dict[str, Path]:
    """File ID -> path of every ALTO file in the ``<fileSec>``, in file order.

    The ALTO files are those of the ``fileGrp``\\ s whose ``USE`` names ALTO
    (``"ALTO"``, ``"Alto transcription xml files"``, ...). Only when no
    group does are files taken from groups whose ``USE`` is TEXT, FULLTEXT
    or OCR, else any file with an XML ``MIMETYPE``. A METS file can link
    other XML transcriptions too (the National Library of Scotland's link a
    remote one before the ALTO), so the group that says ALTO wins.
    """
    tiers: List[Dict[str, Path]] = [{}, {}, {}]
    for grp in _iter(root, "fileGrp"):
        use = (grp.get("USE") or "").strip().lower()
        tier = 0 if "alto" in use else 1 if use in _ALTO_GROUPS else 2
        for f in _children(grp, "file"):
            mime = (f.get("MIMETYPE") or "").lower()
            if tier == 2 and not mime.endswith("xml"):
                continue
            loc = _child(f, "FLocat")
            href = (loc.get(_XLINK_HREF) or loc.get("href")) if loc is not None else None
            if not f.get("ID") or not href:
                continue
            if href.startswith("file://"):
                href = href[len("file://"):]
            tiers[tier][f.get("ID")] = base / href
    return next((t for t in tiers if t), {})


def _mets_page_files(root: ET.Element, alto: Dict[str, Path]) -> List[str]:
    """The ALTO file ID of each page, in the physical structMap's order (else file order)."""
    for smap in _iter(root, "structMap"):
        if (smap.get("TYPE") or "").upper() != "PHYSICAL":
            continue
        pages: List[Tuple[str, str]] = []
        for div in _iter(smap, "div"):
            if (div.get("TYPE") or "").lower() != "page":
                continue
            fid = next((e.get("FILEID") for e in div.iter()
                        if _local(e.tag) in ("fptr", "area") and e.get("FILEID") in alto), None)
            if fid is not None:
                pages.append((div.get("ORDER") or "", fid))
        if pages:
            if all(o.isdigit() for o, _ in pages):
                pages.sort(key=lambda p: int(p[0]))
            return [fid for _, fid in pages]
    return list(alto)


# One article: its id, and its (ALTO file ID, referenced element ID, div TYPE) areas in order
_Article = Tuple[str, List[Tuple[str, str, Optional[str]]]]


def _mets_articles(root: ET.Element, article_types: Sequence[str]) -> Optional[List[_Article]]:
    """The articles of the logical structMap, or None when the file has no logical structMap."""
    logical = [s for s in _iter(root, "structMap") if (s.get("TYPE") or "").upper() == "LOGICAL"]
    if not logical:
        return None
    wanted = {t.upper() for t in article_types}
    articles: List[_Article] = []
    types_seen: set = set()

    def walk(div: ET.Element, article: Optional[_Article], inherited: Optional[str]) -> None:
        own = div.get("TYPE")
        if own:
            types_seen.add(own)
        if article is None and own and own.upper() in wanted:
            article = (div.get("ID") or f"article{len(articles) + 1}", [])
            articles.append(article)
        typ = own or inherited
        for c in div:
            name = _local(c.tag)
            if name == "div":
                walk(c, article, typ)
            elif name == "fptr" and article is not None:
                for area in _iter(c, "area"):
                    if area.get("FILEID") and area.get("BEGIN"):
                        article[1].append((area.get("FILEID"), area.get("BEGIN"), typ))

    for smap in logical:
        for c in _children(smap, "div"):
            walk(c, None, None)
    if not articles:
        raise ValueError(
            f"no div in the logical structMap has TYPE in {sorted(wanted)}. The TYPEs in this file "
            f"are {sorted(types_seen)}: pass the ones that mark articles as article_types=...")
    return articles


def _alto_ref_map(page: ET.Element, elements: List[ET.Element]) -> Dict[str, List[int]]:
    """ALTO element ID -> the regions it refers to.

    An element inside a region (or the region itself) refers to that region;
    an element containing regions, such as a ``ComposedBlock``, to all of
    them, in document order.
    """
    index = {id(el): i for i, el in enumerate(elements)}
    refs: Dict[str, List[int]] = {}

    def walk(el: ET.Element, region: Optional[int]) -> List[int]:
        if region is None and id(el) in index:
            region = index[id(el)]
        found: Dict[int, None] = {} if region is None else {region: None}
        for c in el:
            sub = walk(c, region)
            if region is None:
                found.update(dict.fromkeys(sub))
        if el.get("ID"):
            refs[el.get("ID")] = list(found)
        return list(found)

    walk(page, None)
    return refs


def _read_mets_page(
    file_id: str,
    path: Path,
    articles: Optional[List[_Article]],
    level: str,
    image_size: Optional[ImageSize],
    dpi: Optional[float],
    text_only: bool,
) -> TextRegions:
    root, unit, pages = _alto_root(path)
    if len(pages) != 1:
        raise ValueError(f"{path} holds {len(pages)} <Page>s; METS pages must link one ALTO page each")
    elements: List[ET.Element] = []
    tags = _alto_tags(root)
    regions = _read_alto_page(pages[0], unit, tags, level, image_size, dpi, text_only, elements,
                              ssu_tags=_alto_tags(root, ssu=True))
    if articles is None:
        return replace(regions, source_format="mets")

    refs = _alto_ref_map(pages[0], elements)
    groups: List[List[int]] = []
    mets_labels: List[Optional[str]] = [None] * len(regions)
    unknown = 0
    for _, areas in articles:
        members: Dict[int, None] = {}
        for fid, begin, typ in areas:
            if fid != file_id:
                continue
            if begin not in refs:
                unknown += 1
                continue
            for i in refs[begin]:
                members[i] = None
                if mets_labels[i] is None:
                    mets_labels[i] = typ
        if members:
            groups.append(list(members))
    if unknown:
        warnings.warn(f"{unknown} METS areas point to IDs not found in {path.name}; they were ignored",
                      UserWarning, stacklevel=3)
    # Per region: the ALTO TAGREFS class, else the METS div TYPE, else the non-text kind
    labels = [
        _alto_label(el, tags) or mets or (None if _local(el.tag) not in _ALTO_NON_TEXT
                                          else _ALTO_NON_TEXT[_local(el.tag)])
        for el, mets in zip(elements, mets_labels)
    ]
    return replace(regions, labels=labels if any(l is not None for l in labels) else None,
                   reading_order=groups, source_format="mets")


def _mets_document(
    source: Union[str, Path], article_types: Union[str, Sequence[str]],
) -> Tuple[Dict[str, Path], List[str], Optional[List[_Article]]]:
    root = _parse(source)
    if not any(_local(e.tag) == "structMap" for e in root.iter()):
        raise ValueError("no <structMap> element found; is this a METS file?")
    is_text = isinstance(source, str) and source.lstrip().startswith("<")
    base = Path.cwd() if is_text else Path(source).parent
    alto = _mets_alto_files(root, base)
    if not alto:
        raise ValueError("this METS file links no ALTO files (no fileGrp with USE ALTO, TEXT, "
                         "FULLTEXT or OCR, and no file with an XML MIMETYPE)")
    if isinstance(article_types, str):
        article_types = (article_types,)
    articles = _mets_articles(root, article_types)
    if articles is None:
        warnings.warn("this METS file has no logical structMap, so its pages have no article groups",
                      UserWarning, stacklevel=3)
    return alto, _mets_page_files(root, alto), articles


def read_mets(
    source: Union[str, Path],
    *,
    page: Optional[int] = None,
    level: str = "region",
    article_types: Union[str, Sequence[str]] = ("ARTICLE",),
    image_size: Optional[ImageSize] = None,
    dpi: Optional[float] = None,
    text_only: bool = False,
) -> TextRegions:
    """Read one page of a METS/ALTO document, with its articles.

    METS links a document's ALTO files (one per page) and, in its logical
    structMap, lists each article's blocks by ALTO ID. The page is read as by
    :func:`read_alto`, and the articles fill in:

    - :attr:`TextRegions.reading_order`: one group per article on this page,
      its regions in the order the METS lists them. Regions in no article
      (running heads, page numbers) are in no group.
    - :attr:`TextRegions.labels`: the ``TYPE`` of the innermost METS ``div``
      that lists each region (``HEADING``, ``PARAGRAPH``, ...), unless the
      ALTO ``TAGREFS`` give the region a class. Illustrations listed nowhere
      are classed ``"illustration"``.

    So :func:`~mote_error.tag_ssus` splits each article into SSUs at changes
    of class, column breaks and gaps, and never joins two articles.

    An area may point at a region, at an element inside one (a ``TextLine``
    when reading regions), or at an element holding several (a
    ``ComposedBlock``). Only the area's ``BEGIN`` is used.

    Args:
        source: Path to the METS file. ALTO paths in it are resolved relative
            to its folder (or the current folder, if ``source`` is the
            file's contents as a string).
        page: Which page to read, counting from 0 in the physical
            structMap's order. Needed when the document has several pages;
            :func:`read_mets_pages` reads them all.
        level: As for :func:`read_alto`.
        article_types: The logical ``div`` ``TYPE`` (or TYPEs) that marks an
            article, case ignored. The outermost matching ``div`` is the
            article; anything inside it belongs to it.
        image_size: As for :func:`read_alto`, for this page.
        dpi: As for :func:`read_alto`.
        text_only: As for :func:`read_alto`.
    """
    _check_level(level)
    alto, files, articles = _mets_document(source, article_types)
    if page is None:
        if len(files) > 1:
            raise ValueError(
                f"this METS document has {len(files)} pages. Pass page=i (counting from 0) to read "
                "one, or use read_mets_pages() to read them all")
        page = 0
    if not 0 <= page < len(files):
        raise ValueError(f"page={page} is out of range: this document has {len(files)} pages")
    return _read_mets_page(files[page], alto[files[page]], articles, level, image_size, dpi, text_only)


def read_mets_pages(
    source: Union[str, Path],
    *,
    level: str = "region",
    article_types: Union[str, Sequence[str]] = ("ARTICLE",),
    image_sizes: Optional[Sequence[ImageSize]] = None,
    dpi: Optional[float] = None,
    text_only: bool = False,
) -> List[TextRegions]:
    """Read every page of a METS/ALTO document, one :class:`TextRegions` each.

    Arguments are as for :func:`read_mets`, except that ``image_sizes`` gives
    one ``(width, height)`` per page. An article spanning pages is a group on
    each of them.
    """
    _check_level(level)
    alto, files, articles = _mets_document(source, article_types)
    if image_sizes is not None and len(image_sizes) != len(files):
        raise ValueError(f"got {len(image_sizes)} image_sizes for {len(files)} pages")
    return [
        _read_mets_page(fid, alto[fid], articles, level,
                        image_sizes[i] if image_sizes is not None else None, dpi, text_only)
        for i, fid in enumerate(files)
    ]


# ---------------------------------------------------------------------------
# DocLang
# ---------------------------------------------------------------------------

# Elements of an element head: properties, not body content
_DCL_HEAD = {"label", "thread", "xref", "href", "layer", "location", "caption",
             "description", "summary", "custom"}
_DCL_SEMANTIC = {"text", "heading", "footnote", "page_header", "page_footer", "field_region", "list",
                 "table", "index", "formula", "code", "picture", "marker", "group", "field_heading",
                 "field_item", "key", "value", "hint", "caption", "track", "cover", "frame", "audio",
                 "voice", "chapter"}
# OTSL cell tokens and list / track item starts: they separate the text around them
_DCL_TOKENS = {"fcel", "ecel", "ched", "rhed", "corn", "srow", "lcel", "ucel", "xcel", "nl",
               "ldiv", "bdiv"}
_DCL_PAYLOAD = {"src", "tabular", "checkbox", "hours", "minutes", "seconds", "msecs"}
_DCL_WS = re.compile(r"([ \t\r\n]+)")
# Namespace of mote_error's own elements in a DocLang <custom> (SSU ids), as the
# spec recommends for shared documents
MOTE_NS = "https://github.com/THE-3TC/mote_error/ns/1"


def _dcl_head(el: ET.Element) -> Dict[str, ET.Element]:
    """The leading element-head children of ``el`` (locations under ``"location"`` are the first)."""
    return {_local(c.tag): c for c in el if _local(c.tag) in _DCL_HEAD}


def _dcl_box(el: ET.Element, default_res: Tuple[int, int]) -> Optional[Tuple[float, float, float, float]]:
    """The element's location as normalised x0, y0, x1, y1 in [0, 1], or None.

    Only its head's locations count: those of a table's cells come after.
    """
    locs = []
    for c in el:
        name = _local(c.tag)
        if name not in _DCL_HEAD:
            break
        if name == "location":
            locs.append(c)
    return _dcl_locs(locs, default_res)


def _dcl_locs(locs: List[ET.Element], default_res: Tuple[int, int]) -> Optional[Tuple[float, float, float, float]]:
    if len(locs) != 4:
        return None
    out = []
    for i, loc in enumerate(locs):
        res = float(loc.get("resolution") or default_res[i % 2])
        out.append(float(loc.get("value")) / res)
    return out[0], out[1], out[2], out[3]


def _dcl_collapse(tokens: List[Tuple[bool, str]]) -> str:
    """Apply DocLang's whitespace rules: ``(literal, text)`` pieces, literal for ``<content>``."""
    out: List[str] = []
    space = False
    for literal, text in tokens:
        if literal:
            if text:
                if space and out:
                    out.append(" ")
                out.append(text)
                space = False
            continue
        for part in _DCL_WS.split(text):
            if not part:
                continue
            if _DCL_WS.fullmatch(part):
                space = True
            else:
                if space and out:
                    out.append(" ")
                out.append(part)
                space = False
    return "".join(out)


def _dcl_text(el: ET.Element, exclude: set) -> str:
    """The body text of ``el``, without element heads and without regions in ``exclude``."""
    tokens: List[Tuple[bool, str]] = []

    def gather(e: ET.Element) -> None:
        if e.text:
            tokens.append((False, e.text))
        for c in e:
            name = _local(c.tag)
            if name in _DCL_HEAD or name in _DCL_PAYLOAD or name == "picture" or id(c) in exclude:
                tokens.append((False, " ") if id(c) in exclude else (False, ""))
            elif name == "content":
                tokens.append((True, "".join(c.itertext())))
            elif name in _DCL_TOKENS:
                tokens.append((False, " "))
                gather(c)  # an <ldiv> may hold a <marker>
            else:
                gather(c)
            if c.tail:
                tokens.append((False, c.tail))

    gather(el)
    return _dcl_collapse(tokens)


# OTSL cell tokens that start a cell; the others continue a merged cell
_OTSL_START = {"fcel", "ecel", "ched", "rhed", "corn", "srow"}
_OTSL_MERGE = {"lcel", "ucel", "xcel"}


def _dcl_table(el: ET.Element) -> Optional[str]:
    """A ``<table>`` (or ``<index>``)'s cells, from its OTSL tokens, as CSV; None if it has none.

    A table nested in a cell is part of that cell's text.
    """
    rows: List[List[Tuple[str, List[Tuple[bool, str]]]]] = [[]]
    tokens: Optional[List[Tuple[bool, str]]] = None
    for c in el:
        name = _local(c.tag)
        if name in _OTSL_START or name in _OTSL_MERGE:
            tokens = []
            rows[-1].append((name, tokens))
        elif name == "nl":
            rows.append([])
            tokens = None
        elif tokens is None or name in _DCL_HEAD or name in _DCL_PAYLOAD or name == "picture":
            pass  # the table's own head; a cell's head
        elif name == "content":
            tokens.append((True, "".join(c.itertext())))
        else:  # a semantic element in the cell: its text, kept as it is
            tokens += [(False, " "), (True, _dcl_text(c, set())), (False, " ")]
        if tokens is not None and c.tail:
            tokens.append((False, c.tail))
    rows = [row for row in rows if row]
    cells = []
    for r, row in enumerate(rows):
        for k, (token, toks) in enumerate(row):
            if token not in _OTSL_START:
                continue
            cs = 1
            while k + cs < len(row) and row[k + cs][0] in ("lcel", "xcel"):
                cs += 1
            rs = 1
            while r + rs < len(rows) and k < len(rows[r + rs]) and rows[r + rs][k][0] in ("ucel", "xcel"):
                rs += 1
            cells.append((r, k, rs, cs, _dcl_collapse(toks)))
    return _csv(cells) if cells else None


def _dcl_regions(
    body: List[ET.Element], default_res: Tuple[int, int], text_only: bool = False,
) -> Tuple[list, int]:
    """Located elements (pictures too, unless ``text_only``) in document order, as (element, normalised box); and the
    number of elements with text but no location outside any region."""
    found: List[Tuple[ET.Element, Tuple[float, float, float, float]]] = []
    orphans = 0

    def visit(el: ET.Element, in_region: bool, in_table: bool) -> None:
        """``in_region``: an ancestor region holds this element's text; ``in_table``: and it
        is a table, whose cells are part of it rather than regions of their own."""
        nonlocal orphans
        name = _local(el.tag)
        box = None if in_table else _dcl_box(el, default_res)
        is_region = box is not None and not (text_only and name == "picture")
        if is_region:
            found.append((el, box))  # type: ignore[arg-type]
        elif not in_region and name != "picture" and (
                (el.text or "").strip() or any((c.tail or "").strip() for c in el)):
            orphans += 1
        for c in el:
            cname = _local(c.tag)
            if cname == "caption":
                visit(c, False, False)  # a caption is a component of its own, whatever its host
            elif cname in _DCL_HEAD or cname in _DCL_PAYLOAD or name == "picture":
                continue
            elif cname in _DCL_SEMANTIC or cname == "ldiv":
                visit(c, in_region or is_region, in_table or (is_region and name in ("table", "index")))

    # Each region's reading-order group: its top-level <group>, else the run of
    # ungrouped elements it is in
    keys: List[Tuple[str, int]] = []
    groups_seen = 0
    for k, el in enumerate(body):
        if _local(el.tag) not in _DCL_SEMANTIC:
            continue
        before = len(found)
        visit(el, False, False)
        if _local(el.tag) == "group":
            keys += [("group", k)] * (len(found) - before)
            groups_seen += 1
        else:
            keys += [("run", groups_seen)] * (len(found) - before)
    return found, orphans, keys


def _dcl_load(source: Union[str, Path]) -> Tuple[ET.Element, Dict[int, Tuple[int, int]]]:
    """The ``<doclang>`` root, and for an archive the pixel size of each page image (1-based)."""
    if isinstance(source, str) and source.lstrip().startswith("<"):
        return ET.fromstring(source), {}
    path = Path(source)
    if not zipfile.is_zipfile(path):
        return ET.parse(path).getroot(), {}
    sizes: Dict[int, Tuple[int, int]] = {}
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        doc = "document.xml"
        if "_rels/.rels" in names:
            for rel in ET.fromstring(z.read("_rels/.rels")):
                if (rel.get("Type") or "").endswith("/relationships/document") and rel.get("Target"):
                    doc = rel.get("Target").lstrip("/")
        root = ET.fromstring(z.read(doc))
        for name in names:
            m = re.fullmatch(r"pages/(\d+)\.(png|jpe?g|webp)", name, re.IGNORECASE)
            if m:
                from PIL import Image
                with Image.open(io.BytesIO(z.read(name))) as im:
                    sizes[int(m.group(1))] = im.size
    return root, sizes


def _dcl_pages(root: ET.Element) -> Tuple[List[List[ET.Element]], Tuple[int, int], Dict[Optional[int], Tuple[float, float]]]:
    """Body elements of each page, the default resolution, and the head's ``page_size``s."""
    if _local(root.tag) != "doclang":
        raise ValueError(f"the root element is <{_local(root.tag)}>, not <doclang>; is this a DocLang file?")
    default_res = (512, 512)
    page_sizes: Dict[Optional[int], Tuple[float, float]] = {}
    pages: List[List[ET.Element]] = [[]]
    for c in root:
        name = _local(c.tag)
        if name == "head":
            for h in c:
                hname = _local(h.tag)
                if hname == "default_resolution":
                    default_res = (int(h.get("width", 512)), int(h.get("height", 512)))
                elif hname == "page_size" and h.get("width") and h.get("height"):
                    no = int(h.get("page_no")) if h.get("page_no") else None
                    page_sizes[no] = (float(h.get("width")), float(h.get("height")))
        elif name == "page_break":
            pages.append([])
        else:
            pages[-1].append(c)
    return pages, default_res, page_sizes


def _read_dcl_page(
    body: List[ET.Element],
    default_res: Tuple[int, int],
    frame: Tuple[float, float],
    image_size: Optional[ImageSize],
    text_only: bool = False,
) -> TextRegions:
    found, orphans, keys = _dcl_regions(body, default_res, text_only)
    if orphans:
        warnings.warn(f"{orphans} DocLang elements have text but no location and were skipped",
                      UserWarning, stacklevel=3)
    exclude = {id(el) for el, _ in found}
    w, h = frame
    polys, texts, labels, attrs, is_text, ssu, tables = [], [], [], [], [], [], []
    for el, (x0, y0, x1, y1) in found:
        polys.append(np.array([[x0 * w, y0 * h], [x1 * w, y0 * h], [x1 * w, y1 * h], [x0 * w, y1 * h]],
                              dtype=np.float64))
        name = _local(el.tag)
        table = _dcl_table(el) if name in ("table", "index") else None
        tables.append(name in ("table", "index"))
        if table is not None:
            texts.append(table)
        else:
            texts.append("" if name == "picture" else _dcl_text(el, exclude - {id(el)}))
        # A table with no text is a frame whose content is unknown: not text, like a picture
        is_text.append(name != "picture" and bool(texts[-1]) or name not in ("picture", "table", "index"))
        head = _dcl_head(el)
        label = head["label"].get("value", "undefined") if "label" in head else "undefined"
        # A <label> is the element's subclass, except on <code>, where it names the language
        labels.append(label if label != "undefined" and name != "code" else name)
        custom = head.get("custom")
        ssu_el = None if custom is None else next(
            (c for c in custom if c.tag == f"{{{MOTE_NS}}}ssu" and c.get("value") is not None), None)
        ssu.append(None if ssu_el is None else ssu_el.get("value"))
        a = {"element": name, **el.attrib}
        for key, attr in (("label", "value"), ("layer", "value"), ("thread", "thread_id"), ("xref", "thread_id")):
            if key in head and head[key].get(attr) is not None:
                a["thread_id" if key == "thread" else "xref" if key == "xref" else key] = head[key].get(attr)
        attrs.append(a)
    size = image_size if image_size is not None else (int(round(w)), int(round(h)))
    return TextRegions(
        polygons=polys, texts=texts, image_size=size, ids=[None] * len(polys),
        labels=labels, attributes=attrs, level="region",
        reading_order=[idx for idx in _group_by(keys).values()] if polys else [[]],
        source_format="doclang", is_text=is_text,
        ssu_ids=ssu if any(v is not None for v in ssu) else None,
        is_table=tables if any(tables) else None,
    )


def _group_by(keys: List[Hashable]) -> Dict[Hashable, List[int]]:
    """Indices grouped by key, in order of first appearance."""
    out: Dict[Hashable, List[int]] = {}
    for i, k in enumerate(keys):
        out.setdefault(k, []).append(i)
    return out


def _dcl_frame(
    i: int,
    default_res: Tuple[int, int],
    page_sizes: Dict[Optional[int], Tuple[float, float]],
    archive_sizes: Dict[int, Tuple[int, int]],
    image_size: Optional[ImageSize],
) -> Tuple[float, float]:
    if image_size is not None:
        return _check_image_size(image_size)
    if i + 1 in archive_sizes:
        return archive_sizes[i + 1]
    if i + 1 in page_sizes:
        return page_sizes[i + 1]
    if None in page_sizes:
        return page_sizes[None]
    return default_res


def read_doclang(
    source: Union[str, Path],
    *,
    page: Optional[int] = None,
    image_size: Optional[ImageSize] = None,
    text_only: bool = False,
) -> TextRegions:
    """Read the regions of one page of a DocLang document (``.dclg`` or ``.dclx``).

    Every semantic element with a ``<location>`` box is a region: a
    ``text``, ``heading``, ``caption``, ``list`` item, ``table``,
    ``formula``, ``page_footer`` and so on. Its class is its ``<label>``
    (the element's subclass) when it has one, else its element name; a
    ``<code>`` label names the language, so code is always ``code``. Its
    text follows DocLang's whitespace rules, without the text of
    regions nested in it (a located sub-list item is a region of its own).
    A ``table`` is one region, cells included; one with no cells is a frame
    whose content is unknown, read as non-text. A ``picture`` is a region
    with empty text (its ``class``, e.g. ``chart``, is in
    :meth:`TextRegions.attribute`); its captions are regions of their own.
    Elements with text but no location are skipped, with a warning.

    The reading order is the document order, as DocLang defines it. Each
    top-level ``<group>`` is a reading-order group, as is each run of
    elements between groups, so no SSU crosses a group. SSU ids written
    by :func:`~mote_error.write_doclang` (``<custom><mote:ssu
    value="X"/></custom>``) fill :attr:`TextRegions.ssu_ids`. Each
    region's ``thread_id`` (fragments of one component split across columns
    or pages), ``layer`` and ``label`` are in :meth:`TextRegions.attribute`;
    they do not join SSUs, so :func:`~mote_error.tag_ssus` still splits a
    paragraph continued in the next column.

    DocLang coordinates are on a grid (512 by 512 unless the file sets
    ``<default_resolution>``), normalised to the page. They are scaled to
    the first of: ``image_size``; the page image in a ``.dclx`` archive;
    the head's ``<page_size>``; the grid itself.

    Args:
        source: Path to a ``.dclg`` file or ``.dclx`` archive, or the
            markup as a string.
        page: Which page to read, counting from 0; pages are separated by
            ``<page_break/>``. Needed when the document has several pages;
            :func:`read_doclang_pages` reads them all.
        image_size: ``(width, height)`` in pixels of the image you will use.
        text_only: Leave out pictures.
    """
    root, archive_sizes = _dcl_load(source)
    pages, default_res, page_sizes = _dcl_pages(root)
    if page is None:
        if len(pages) > 1:
            raise ValueError(
                f"this DocLang document has {len(pages)} pages. Pass page=i (counting from 0) to read "
                "one, or use read_doclang_pages() to read them all")
        page = 0
    if not 0 <= page < len(pages):
        raise ValueError(f"page={page} is out of range: this document has {len(pages)} pages")
    frame = _dcl_frame(page, default_res, page_sizes, archive_sizes, image_size)
    return _read_dcl_page(pages[page], default_res, frame, image_size, text_only)


def read_doclang_pages(
    source: Union[str, Path],
    *,
    image_sizes: Optional[Sequence[ImageSize]] = None,
    text_only: bool = False,
) -> List[TextRegions]:
    """Read every page of a DocLang document, one :class:`TextRegions` each.

    Arguments are as for :func:`read_doclang`, except that ``image_sizes``
    gives one ``(width, height)`` per page.
    """
    root, archive_sizes = _dcl_load(source)
    pages, default_res, page_sizes = _dcl_pages(root)
    if image_sizes is not None and len(image_sizes) != len(pages):
        raise ValueError(f"got {len(image_sizes)} image_sizes for {len(pages)} pages")
    out = []
    for i, body in enumerate(pages):
        size = image_sizes[i] if image_sizes is not None else None
        out.append(_read_dcl_page(body, default_res,
                                  _dcl_frame(i, default_res, page_sizes, archive_sizes, size), size,
                                  text_only))
    return out


__all__ = ["read_page_xml", "read_alto", "read_alto_pages", "read_mets", "read_mets_pages",
           "read_doclang", "read_doclang_pages", "TextRegions"]
