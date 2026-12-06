"""Readers for PAGE XML and ALTO XML, the two standard OCR/layout formats,
and for METS documents that link ALTO pages into articles.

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

Only text elements are read: images, tables' frames and separators are not.

Ground truth needs SSU ids. Use the ones in the file
(``page.custom("structure", "id")`` for PAGE tagged by the experiments'
tagger, ``page.attribute("SSU")`` for ALTO), or infer them from the file's
classes and reading order with :func:`~mote_error.tag_ssus`.
"""

from __future__ import annotations

import re
import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Hashable, List, Optional, Sequence, Tuple, Union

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
    """Regions and their text, read from one PAGE or ALTO page.

    Attributes:
        polygons: One ``(K, 2)`` pixel polygon per region (a rectangle for
            ALTO and for rectangular PAGE regions).
        texts: The text of each region, in the same order. Lines are joined
            with newlines and words with spaces.
        image_size: ``(width, height)`` of the pixel frame, if the file
            records it or it was given.
        ids: Each region's ``id`` / ``ID`` attribute.
        labels: Each region's class: the PAGE ``type`` (region level only),
            for ALTO the ``LABEL`` of the tag its ``TAGREFS`` points to, or
            for METS the ``TYPE`` of the logical ``div`` listing it. None
            when the file gives no classes.
        attributes: Each region's raw XML attributes.
        level: The ``level`` the file was read at.
        reading_order: Groups of region indices, each in reading order, from
            PAGE's ``<ReadingOrder>`` (region level only) or METS articles
            (one group each). No SSU crosses a group. None means the file
            has none, so document order is all there is.
        source_format: ``"page"``, ``"alto"`` or ``"mets"``.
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

    def __len__(self) -> int:
        return len(self.texts)

    def __repr__(self) -> str:
        return (f"TextRegions({len(self)} {self.level}s, {sum(map(len, self.texts))} characters, "
                f"image_size={self.image_size})")

    @property
    def text(self) -> str:
        """The page's text: every region's text, one region per line."""
        return "\n".join(self.texts)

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
                :meth:`custom` or :meth:`attribute`. Without ``ssu_ids`` each
                region is its own SSU and a warning is given; pass
                ``"per_region"`` to choose that deliberately.
            image_size: ``(width, height)``, if the file does not record it.
        """
        size = image_size if image_size is not None else self.image_size
        if size is None:
            raise ValueError("this file does not record the image size; pass image_size=(width, height)")
        size = _check_image_size(size)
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


_CUSTOM_RE = re.compile(r"([\w-]+)\s*\{([^}]*)\}")


def _parse_custom(custom: str) -> List[Tuple[str, Dict[str, str]]]:
    """``(key, fields)`` per entry, in order; repeated keys stay separate."""
    out: List[Tuple[str, Dict[str, str]]] = []
    for key, body in _CUSTOM_RE.findall(custom or ""):
        fields: Dict[str, str] = {}
        for part in body.split(";"):
            if ":" in part:
                k, v = part.split(":", 1)
                fields[k.strip()] = v.strip()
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
# Each element's text comes from its children when they have any, joined with this
_PAGE_CHILD = {"TextRegion": ("TextLine", "\n"), "TextLine": ("Word", " "), "Word": ("Glyph", "")}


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
    """Leaf ``OrderedGroup``s of the ``<ReadingOrder>``, as region indices.

    Regions the reading order does not reach are in no group.
    """
    ro = _child(page, "ReadingOrder")
    if ro is None:
        return None
    index = {rid: i for i, rid in enumerate(ids) if rid is not None}
    groups = []
    for group in _iter(ro, "OrderedGroup"):
        refs = _children(group, "RegionRefIndexed")
        if not refs:
            continue
        refs = sorted(refs, key=lambda r: int(r.get("index", 0)))
        members = [index[r.get("regionRef")] for r in refs if r.get("regionRef") in index]
        if members:
            groups.append(members)
    return groups


def read_page_xml(
    source: Union[str, Path],
    *,
    level: str = "region",
    reading: Union[str, int] = "best",
    image_size: Optional[ImageSize] = None,
) -> TextRegions:
    """Read the text regions of a PAGE XML file (any version from 2010).

    Args:
        source: Path to the file, or its contents as a string.
        level: ``"region"`` (``TextRegion``), ``"line"`` (``TextLine``) or
            ``"word"`` (``Word``).
        reading: Which ``TextEquiv`` to take when there are several:
            ``"best"`` (highest ``conf``, else ``index="1"``, else the first),
            or a specific ``index``. Elements without that index have no text.
        image_size: ``(width, height)`` to rescale the coordinates to, if the
            image you will use differs from the one the file describes.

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

    elements = _iter(page, _PAGE_ELEMENT[level])
    if level == "region":  # nested regions would count their text twice: keep the innermost
        elements = [e for e in elements if not _iter(e, "TextRegion")[1:]]

    polys, texts, ids, labels, attrs = [], [], [], [], []
    skipped = 0
    for el in elements:
        poly = _page_points(el)
        if poly is None:
            skipped += 1
            continue
        polys.append(poly)
        texts.append(_page_text(el, reading))
        ids.append(el.get("id"))
        labels.append(el.get("type"))
        attrs.append(dict(el.attrib))
    if skipped:
        warnings.warn(f"{skipped} {_PAGE_ELEMENT[level]} elements have no coordinates and were skipped",
                      UserWarning, stacklevel=2)

    size = file_size
    if image_size is not None:
        image_size = _check_image_size(image_size)
        if file_size is not None:
            polys = _rescale(polys, image_size[0] / file_size[0], image_size[1] / file_size[1])
        size = image_size
    is_region = level == "region"
    return TextRegions(
        polygons=polys, texts=texts, image_size=size, ids=ids,
        labels=labels if is_region and any(l is not None for l in labels) else None,
        attributes=attrs, level=level,
        reading_order=_page_reading_order(page, ids) if is_region else None,
        source_format="page",
    )


# ---------------------------------------------------------------------------
# ALTO XML
# ---------------------------------------------------------------------------

_ALTO_ELEMENT = {"region": "TextBlock", "line": "TextLine", "word": "String"}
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


def _alto_tags(root: ET.Element) -> Dict[str, str]:
    """Tag ID -> LABEL for the tags that name a class (not named entities or roles)."""
    out: Dict[str, str] = {}
    for tags in _iter(root, "Tags"):
        for tag in tags:
            if _local(tag.tag) in _ALTO_CLASS_TAGS and tag.get("ID") and tag.get("LABEL"):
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


def _read_alto_page(
    page: ET.Element,
    unit: str,
    tags: Dict[str, str],
    level: str,
    image_size: Optional[ImageSize],
    dpi: Optional[float],
    elements: Optional[List[ET.Element]] = None,
) -> TextRegions:
    """One ALTO page; ``elements``, if given, collects each region's element."""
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

    polys, texts, ids, labels, attrs = [], [], [], [], []
    skipped = 0
    for el in _iter(page, _ALTO_ELEMENT[level]):
        poly = _alto_shape(el)
        if poly is None:
            box = _alto_box(el)
            if box is None:
                skipped += 1
                continue
            x, y, w, h = box
            poly = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float64)
        polys.append(poly * np.array([sx, sy]))
        if elements is not None:
            elements.append(el)
        texts.append(_alto_text(el))
        ids.append(el.get("ID"))
        labels.append(_alto_label(el, tags))
        attrs.append(dict(el.attrib))
    if skipped:
        warnings.warn(f"{skipped} {_ALTO_ELEMENT[level]} elements have no position and were skipped",
                      UserWarning, stacklevel=3)
    return TextRegions(
        polygons=polys, texts=texts, image_size=size, ids=ids,
        labels=labels if any(l is not None for l in labels) else None,
        attributes=attrs, level=level, reading_order=None, source_format="alto",
    )


def read_alto(
    source: Union[str, Path],
    *,
    level: str = "region",
    page: Optional[int] = None,
    image_size: Optional[ImageSize] = None,
    dpi: Optional[float] = None,
) -> TextRegions:
    """Read the text regions of one page of an ALTO XML file (any version).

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
    ``StructureTag`` or ``OtherTag`` it points to.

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
    return _read_alto_page(pages[page], unit, _alto_tags(root), level, image_size, dpi)


def read_alto_pages(
    source: Union[str, Path],
    *,
    level: str = "region",
    image_sizes: Optional[Sequence[ImageSize]] = None,
    dpi: Optional[float] = None,
) -> List[TextRegions]:
    """Read every page of an ALTO XML file, one :class:`TextRegions` each.

    Arguments are as for :func:`read_alto`, except that ``image_sizes`` gives
    one ``(width, height)`` per page, since each ``<Page>`` has its own size.
    """
    _check_level(level)
    root, unit, pages = _alto_root(source)
    if image_sizes is not None and len(image_sizes) != len(pages):
        raise ValueError(f"got {len(image_sizes)} image_sizes for {len(pages)} pages")
    tags = _alto_tags(root)
    return [
        _read_alto_page(p, unit, tags, level, image_sizes[i] if image_sizes is not None else None, dpi)
        for i, p in enumerate(pages)
    ]


# ---------------------------------------------------------------------------
# METS (with ALTO)
# ---------------------------------------------------------------------------

_XLINK_HREF = "{http://www.w3.org/1999/xlink}href"
_ALTO_GROUPS = {"alto", "text", "fulltext", "ocr"}


def _mets_alto_files(root: ET.Element, base: Path) -> Dict[str, Path]:
    """File ID -> path of every ALTO file in the ``<fileSec>``, in file order.

    A file counts as ALTO when its ``fileGrp`` ``USE`` is ALTO, TEXT,
    FULLTEXT or OCR, or its ``MIMETYPE`` is an XML type.
    """
    out: Dict[str, Path] = {}
    for grp in _iter(root, "fileGrp"):
        use = (grp.get("USE") or "").strip().lower()
        for f in _children(grp, "file"):
            mime = (f.get("MIMETYPE") or "").lower()
            if use not in _ALTO_GROUPS and not mime.endswith("xml"):
                continue
            loc = _child(f, "FLocat")
            href = (loc.get(_XLINK_HREF) or loc.get("href")) if loc is not None else None
            if not f.get("ID") or not href:
                continue
            if href.startswith("file://"):
                href = href[len("file://"):]
            out[f.get("ID")] = base / href
    return out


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
) -> TextRegions:
    root, unit, pages = _alto_root(path)
    if len(pages) != 1:
        raise ValueError(f"{path} holds {len(pages)} <Page>s; METS pages must link one ALTO page each")
    elements: List[ET.Element] = []
    regions = _read_alto_page(pages[0], unit, _alto_tags(root), level, image_size, dpi, elements)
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
    labels = regions.labels
    if labels is None and any(l is not None for l in mets_labels):
        labels = mets_labels
    return replace(regions, labels=labels, reading_order=groups, source_format="mets")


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
) -> TextRegions:
    """Read one page of a METS/ALTO document, with its articles.

    METS links a document's ALTO files (one per page) and, in its logical
    structMap, lists each article's blocks by ALTO ID. The page is read as by
    :func:`read_alto`, and the articles fill in:

    - :attr:`TextRegions.reading_order`: one group per article on this page,
      its regions in the order the METS lists them. Regions in no article
      (running heads, page numbers) are in no group.
    - :attr:`TextRegions.labels`: the ``TYPE`` of the innermost METS ``div``
      that lists each region (``HEADING``, ``PARAGRAPH``, ...), when the ALTO
      file has no ``TAGREFS`` classes of its own.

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
    return _read_mets_page(files[page], alto[files[page]], articles, level, image_size, dpi)


def read_mets_pages(
    source: Union[str, Path],
    *,
    level: str = "region",
    article_types: Union[str, Sequence[str]] = ("ARTICLE",),
    image_sizes: Optional[Sequence[ImageSize]] = None,
    dpi: Optional[float] = None,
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
                        image_sizes[i] if image_sizes is not None else None, dpi)
        for i, fid in enumerate(files)
    ]


__all__ = ["read_page_xml", "read_alto", "read_alto_pages", "read_mets", "read_mets_pages", "TextRegions"]
