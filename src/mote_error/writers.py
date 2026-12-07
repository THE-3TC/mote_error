"""Write :class:`~mote_error.TextRegions` as PAGE XML, ALTO XML or DocLang.

Results kept in a DataFrame (after OCR, layout analysis or SSU tagging) can be
distributed in a standard format::

    for name, page in TextRegions.pages_from_dataframe(df).items():
        write_page_xml(page, f"page/{Path(name).stem}.xml", image_filename=name)

Any reader's output can be written too, which converts between formats. The
files validate against the official schemas (PAGE 2019-07-15, ALTO 4.4), and
the readers read back the same regions, texts, classes, SSUs and reading
order.

SSUs, which neither format has a field for, are written as the readers expect
them:

- PAGE: ``<Labels><Label type="ssu" value="X"/></Labels>`` on each region,
  PAGE's own place for semantic labels.
- ALTO: a ``StructureTag`` with ``TYPE="ssu"`` and ``LABEL="X"``, referenced
  from each block's ``TAGREFS``.
"""

from __future__ import annotations

import re
import warnings
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Hashable, List, Optional, Sequence, Union

import numpy as np

from mote_error.inputs import _check_image_size
from mote_error.readers import MOTE_NS, _ALTO_NON_TEXT, _PAGE_NON_TEXT, TextRegions, _rectangle

PAGE_NS = "http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15"
ALTO_NS = "http://www.loc.gov/standards/alto/ns-v4#"
_XSI = "http://www.w3.org/2001/XMLSchema-instance"

# TextRegion types the PAGE schema allows; any other class is written as type="other"
# with the class in custom="structure {type:...}", where read_page_xml finds it.
_PAGE_TEXT_TYPES = {
    "paragraph", "heading", "caption", "header", "footer", "page-number", "drop-capital", "credit",
    "floating", "signature-mark", "catch-word", "marginalia", "footnote", "footnote-continued",
    "endnote", "TOC-entry", "list-label", "other", "front-cover", "back-cover",
}
_PAGE_KIND_ELEMENT = {kind: element for element, kind in _PAGE_NON_TEXT.items()}
_NCNAME = re.compile(r"^[A-Za-z_][\w.\-]*$")
_CUSTOM_RESERVED = re.compile(r"[{};:\\]")


# ---------------------------------------------------------------------------
# Shared
# ---------------------------------------------------------------------------


def _ssu_list(regions: TextRegions, ssu_ids: Optional[Sequence[Optional[Hashable]]]) -> List[Optional[str]]:
    ssu = list(ssu_ids) if ssu_ids is not None else regions.ssu_ids
    if ssu is None:
        return [None] * len(regions)
    if len(ssu) != len(regions):
        raise ValueError(f"got {len(ssu)} ssu_ids for {len(regions)} regions")
    return [None if v is None else str(v) for v in ssu]


def _unique_ids(regions: TextRegions, prefix: str) -> List[str]:
    """The regions' own ids where they are valid, unique XML ids; generated ones otherwise."""
    out: List[str] = []
    seen = set()
    for i, rid in enumerate(regions.ids):
        if rid is None or not _NCNAME.match(rid) or rid in seen:
            rid = f"{prefix}{i + 1}"
            while rid in seen:
                rid += "_"
        seen.add(rid)
        out.append(rid)
    return out


def _flat_order(regions: TextRegions) -> List[int]:
    """Region indices in reading order: the groups first, then any region in none."""
    order: Dict[int, None] = {}
    for group in regions.reading_order or []:
        order.update(dict.fromkeys(group))
    order.update(dict.fromkeys(range(len(regions))))
    return list(order)


def _image_size(regions: TextRegions):
    if regions.image_size is None:
        raise ValueError("these regions have no image_size, which PAGE and ALTO require")
    return _check_image_size(regions.image_size)


def _confidence(attrs: Dict[str, str]) -> Optional[float]:
    try:
        c = float(attrs["confidence"])
    except (KeyError, ValueError):
        return None
    return c if 0.0 <= c <= 1.0 else None


def _finish(root: ET.Element, path: Union[str, Path, None]) -> str:
    ET.indent(root, space="  ")
    xml = ET.tostring(root, encoding="unicode", xml_declaration=False)
    xml = '<?xml version="1.0" encoding="UTF-8"?>\n' + xml + "\n"
    if path is not None:
        Path(path).write_text(xml, encoding="utf-8")
    return xml


# ---------------------------------------------------------------------------
# PAGE XML
# ---------------------------------------------------------------------------


def _custom_value(value: str) -> str:
    """A value for a PAGE ``custom`` attribute: the characters its syntax reserves
    (``{ } ; :`` and ``\\``) as ``\\uXXXX``, which the readers decode."""
    return _CUSTOM_RESERVED.sub(lambda m: f"\\u{ord(m.group()):04x}", value)


def _page_points(poly: np.ndarray, size) -> str:
    pts = np.clip(np.rint(poly), 0, [size[0], size[1]]).astype(int)
    return " ".join(f"{x},{y}" for x, y in pts)


def _page_box(polys: List[np.ndarray], size) -> str:
    """PAGE points of the bounding box of ``polys``, outward to whole pixels."""
    pts = np.vstack(polys)
    (x0, y0), (x1, y1) = np.floor(pts.min(axis=0)), np.ceil(pts.max(axis=0))
    return _page_points(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]), size)


def write_page_xml(
    regions: TextRegions,
    path: Union[str, Path, None] = None,
    *,
    ssu_ids: Optional[Sequence[Optional[Hashable]]] = None,
    image_filename: Optional[str] = None,
    creator: str = "mote_error",
    words: Optional[TextRegions] = None,
) -> str:
    """Write regions as a PAGE XML file (schema 2019-07-15).

    With ``words``, the text regions they belong to are written from them
    instead of from their text, so the file holds positioned lines and words:
    keep word-level ground truth this way. See ``words`` below.

    - Text regions become ``TextRegion``\\ s, with their text as a
      ``TextEquiv``. A class the schema allows (``paragraph``,
      ``heading``, ...) is the ``type``; any other is written as
      ``type="other"`` with the class in ``custom="structure {type:...}"``.
    - Non-text regions become the matching region (``image`` ->
      ``ImageRegion``, ``table`` -> ``TableRegion``, ...), else an
      ``ImageRegion`` with the class in ``custom``.
    - A table (:attr:`TextRegions.is_table`) becomes a ``TableRegion``
      holding one ``TextRegion`` of the same shape with the table's text
      (CSV). Cells are not written: for that, use the format's own tools.
    - SSUs go in each region's ``<Labels><Label type="ssu" value="X"/></Labels>``.
    - The reading order is written as a ``<ReadingOrder>``: one
      ``OrderedGroup`` per group of :attr:`TextRegions.reading_order`, or
      one for all regions in their order.
    - A ``confidence`` (from :meth:`TextRegions.from_dataframe`) between 0
      and 1 becomes the ``Coords`` ``conf``.
    - Without ``words``, a region holds no ``TextLine``\\ s: its text is
      only the region's ``TextEquiv``, since lines are not made up.

    Coordinates are rounded to whole pixels, as PAGE requires.

    Args:
        regions: The page. It needs an ``image_size``.
        path: Where to write the file; None only returns the XML.
        ssu_ids: The SSU of each region; defaults to ``regions.ssu_ids``.
        image_filename: The page image's file name, recorded in the file;
            defaults to ``path``'s name with ``.png``.
        creator: Recorded as the file's ``Creator``.
        words: Positioned words, each knowing its region and line, as for
            :func:`write_alto` (``read_page_xml(..., level="word")`` or
            ``read_alto(..., level="word")`` give them). A region given
            words is written from them, in their order: one ``TextLine`` per
            line, its ``Coords`` the box around its words, holding one
            ``Word`` per word with its own ``Coords``; each level has its
            ``TextEquiv`` (a line's words joined by spaces, a region's lines
            by newlines). The region's own text is not used (a warning says
            if it differs from the words). Other regions are written as
            without ``words``.

    Returns:
        The XML as a string.
    """
    size = _image_size(regions)
    ssu = _ssu_list(regions, ssu_ids)
    ids = _unique_ids(regions, "r")
    is_text = regions.is_text or [True] * len(regions)
    labels = regions.labels or [None] * len(regions)
    tables = regions.is_table or [False] * len(regions)
    if image_filename is None:
        image_filename = Path(path).with_suffix(".png").name if path is not None else "page.png"
    lines_of = _words_by_line(regions, words, is_text, tables) if words is not None else {}

    ET.register_namespace("", PAGE_NS)
    q = lambda tag: f"{{{PAGE_NS}}}{tag}"  # noqa: E731
    root = ET.Element(q("PcGts"))
    meta = ET.SubElement(root, q("Metadata"))
    now = datetime.now(timezone.utc).replace(microsecond=0, tzinfo=None).isoformat()
    ET.SubElement(meta, q("Creator")).text = creator
    ET.SubElement(meta, q("Created")).text = now
    ET.SubElement(meta, q("LastChange")).text = now
    page = ET.SubElement(root, q("Page"), imageFilename=image_filename,
                         imageWidth=str(size[0]), imageHeight=str(size[1]))

    # Reading order: each region in its first group only
    groups: List[List[int]] = []
    placed: set = set()
    for group in (regions.reading_order if regions.reading_order is not None else [range(len(regions))]):
        members = [i for i in group if i not in placed]
        placed.update(members)
        if members:
            groups.append(members)
    if groups:
        ro = ET.SubElement(page, q("ReadingOrder"))
        if len(groups) == 1:
            parent = ET.SubElement(ro, q("OrderedGroup"), id="ro_1", caption="Regions reading order")
            for k, i in enumerate(groups[0]):
                ET.SubElement(parent, q("RegionRefIndexed"), index=str(k), regionRef=ids[i])
        else:
            top = ET.SubElement(ro, q("OrderedGroup"), id="ro_0", caption="Regions reading order")
            for g, members in enumerate(groups):
                sub = ET.SubElement(top, q("OrderedGroupIndexed"), id=f"ro_{g + 1}", index=str(g))
                for k, i in enumerate(members):
                    ET.SubElement(sub, q("RegionRefIndexed"), index=str(k), regionRef=ids[i])

    for i in range(len(regions)):
        label = labels[i]
        custom: List[str] = []
        attrs: Dict[str, str] = {"id": ids[i]}
        if tables[i]:
            element = "TableRegion"
            if label is not None and label != "table":
                custom.append(f"structure {{type:{_custom_value(label)};}}")
        elif is_text[i]:
            element = "TextRegion"
            if label is not None:
                if label in _PAGE_TEXT_TYPES:
                    attrs["type"] = label
                else:
                    attrs["type"] = "other"
                    custom.append(f"structure {{type:{_custom_value(label)};}}")
        else:
            element = _PAGE_KIND_ELEMENT.get(label or "", "ImageRegion")
            if label is not None and label not in _PAGE_KIND_ELEMENT:
                custom.append(f"structure {{type:{_custom_value(label)};}}")
        if custom:
            attrs["custom"] = " ".join(custom)
        el = ET.SubElement(page, q(element), attrs)
        coords = ET.SubElement(el, q("Coords"), points=_page_points(regions.polygons[i], size))
        conf = _confidence(regions.attributes[i])
        if conf is not None:
            coords.set("conf", f"{conf:g}")
        if ssu[i] is not None:  # after Coords, before TextEquiv, as the schema orders them
            ET.SubElement(ET.SubElement(el, q("Labels")), q("Label"), type="ssu", value=ssu[i])
        if element == "TableRegion" and regions.texts[i]:  # a TableRegion holds no text itself
            inner = ET.SubElement(el, q("TextRegion"), id=f"{ids[i]}_text")
            ET.SubElement(inner, q("Coords"), points=_page_points(regions.polygons[i], size))
            ET.SubElement(ET.SubElement(inner, q("TextEquiv")), q("Unicode")).text = regions.texts[i]
        elif i in lines_of:
            line_texts = []
            for k, members in enumerate(lines_of[i], start=1):
                lid = f"{ids[i]}_l{k}"
                line = ET.SubElement(el, q("TextLine"), id=lid)
                ET.SubElement(line, q("Coords"), points=_page_box([words.polygons[j] for j in members], size))
                for n, j in enumerate(members, start=1):
                    word = ET.SubElement(line, q("Word"), id=f"{lid}_w{n}")
                    ET.SubElement(word, q("Coords"), points=_page_box([words.polygons[j]], size))
                    ET.SubElement(ET.SubElement(word, q("TextEquiv")), q("Unicode")).text = words.texts[j]
                line_texts.append(" ".join(words.texts[j] for j in members))
                ET.SubElement(ET.SubElement(line, q("TextEquiv")), q("Unicode")).text = line_texts[-1]
            ET.SubElement(ET.SubElement(el, q("TextEquiv")), q("Unicode")).text = "\n".join(line_texts)
        elif is_text[i] and regions.texts[i]:
            ET.SubElement(ET.SubElement(el, q("TextEquiv")), q("Unicode")).text = regions.texts[i]
    return _finish(root, path)


# ---------------------------------------------------------------------------
# ALTO XML
# ---------------------------------------------------------------------------


def _num(v: float) -> str:
    return f"{round(float(v), 2):g}"


def _alto_box(polys: List[np.ndarray]) -> Dict[str, str]:
    """HPOS, VPOS, WIDTH and HEIGHT of the bounding box of ``polys``."""
    pts = np.vstack(polys)
    (x0, y0), (x1, y1) = pts.min(axis=0), pts.max(axis=0)
    return {"HPOS": _num(x0), "VPOS": _num(y0), "WIDTH": _num(x1 - x0), "HEIGHT": _num(y1 - y0)}


def _words_by_line(
    regions: TextRegions, words: TextRegions, is_text: List[bool], tables: List[bool],
) -> Dict[int, List[List[int]]]:
    """Region index -> its words' indices, one list per line, in the words' order."""
    if words.region_index is None or words.line_index is None:
        raise ValueError("words need region_index and line_index: read them with "
                         "read_alto(..., level='word') or read_page_xml(..., level='word'), or build them "
                         "with TextRegions.from_dataframe() from region_index and line_index columns")
    out: Dict[int, Dict[Hashable, List[int]]] = {}
    line_region: Dict[Hashable, int] = {}
    for j, (r, l) in enumerate(zip(words.region_index, words.line_index)):
        if r is None or l is None:
            raise ValueError(f"word {j} ({words.texts[j]!r}) has no region or no line")
        if not 0 <= r < len(regions):
            raise ValueError(f"word {j} ({words.texts[j]!r}): region_index {r} is out of range "
                             f"for {len(regions)} regions")
        if not is_text[r] or tables[r]:
            raise ValueError(f"word {j} ({words.texts[j]!r}) is in region {r}, which is not a "
                             "text region (a non-text region or a table)")
        if line_region.setdefault(l, r) != r:
            raise ValueError(f"line {l!r} has words in regions {line_region[l]} and {r}")
        out.setdefault(r, {}).setdefault(l, []).append(j)
    differ = [r for r, ls in out.items() if regions.texts[r].strip() and
              " ".join(regions.texts[r].split()) != " ".join(words.texts[j] for l in ls.values() for j in l)]
    if differ:
        warnings.warn(f"{_n(len(differ), 'region')}' text differs from their words; the words are written",
                      UserWarning, stacklevel=3)
    return {r: list(ls.values()) for r, ls in out.items()}


def write_alto(
    regions: TextRegions,
    path: Union[str, Path, None] = None,
    *,
    ssu_ids: Optional[Sequence[Optional[Hashable]]] = None,
    image_filename: Optional[str] = None,
    diplomatic_lines: bool = False,
    words: Optional[TextRegions] = None,
) -> str:
    """Write regions as an ALTO XML file (version 4.4, in pixels).

    With ``words``, the text regions they belong to are written from them
    instead of from their text, so the file holds positioned lines and words:
    keep word-level ground truth this way. See ``words`` below.

    - Text regions become ``TextBlock``\\ s, their text ``String``\\ s, one
      per word, inside ``TextLine``\\ s. A region holds no line positions,
      so the ``TextLine``\\ s are written without any: no geometry is made
      up. By default a block's text is one ``TextLine``, since a newline in
      it need not be a line on the page (most modern OCR text is not
      diplomatic). With ``diplomatic_lines=True`` each line of the text
      becomes its own ``TextLine``.
    - ALTO has no tables, so a table (:attr:`TextRegions.is_table`) is a
      ``TextBlock`` holding the table as CSV, one ``TextLine`` per row,
      with a warning.
    - Non-text regions become ``Illustration``\\ s. (ALTO's
      ``GraphicalElement`` is a separator, which is not a region.)
    - Classes become ``LayoutTag``\\ s, and SSUs ``StructureTag``\\ s with
      ``TYPE="ssu"``, both referenced from ``TAGREFS``.
    - A region that is not a rectangle gets a ``<Shape><Polygon>`` as well
      as its bounding box.

    ALTO has no reading order beyond the order of its blocks, so regions are
    written in reading order (:attr:`TextRegions.reading_order`'s groups,
    then any region in none); the groups themselves are not kept.

    Args:
        regions: The page. It needs an ``image_size``.
        path: Where to write the file; None only returns the XML.
        ssu_ids: The SSU of each region; defaults to ``regions.ssu_ids``.
        image_filename: The page image's file name, recorded in the file;
            defaults to ``path``'s name with ``.png``.
        diplomatic_lines: Whether newlines in the texts are the page's
            lines. Reading the file back, each block's text then keeps its
            newlines; otherwise they read as spaces. Either way
            ``read_alto(..., level="line")`` finds no positioned lines.
            Regions written from ``words`` have their own lines.
        words: Positioned words, each knowing its region and line through
            :attr:`TextRegions.region_index` (a position in ``regions``) and
            :attr:`TextRegions.line_index` (any value shared by the words of
            one line), as ``read_alto(..., level="word")`` gives them, or
            :meth:`TextRegions.from_dataframe` from ``region_index`` and
            ``line_index`` columns. A region given words is written from
            them, in their order: one ``TextLine`` per line, its box the
            union of its words' boxes, one ``String`` per word with its box.
            The region keeps its own box, class and SSU; its ``texts`` entry
            is not used (a warning says if it differs from the words). Other
            regions are written as without ``words``.

    Returns:
        The XML as a string.
    """
    size = _image_size(regions)
    ssu = _ssu_list(regions, ssu_ids)
    ids = _unique_ids(regions, "block_")
    is_text = regions.is_text or [True] * len(regions)
    labels = regions.labels or [None] * len(regions)
    tables = regions.is_table or [False] * len(regions)
    if image_filename is None:
        image_filename = Path(path).with_suffix(".png").name if path is not None else "page.png"
    lines_of = _words_by_line(regions, words, is_text, tables) if words is not None else {}

    ET.register_namespace("", ALTO_NS)
    ET.register_namespace("xsi", _XSI)
    q = lambda tag: f"{{{ALTO_NS}}}{tag}"  # noqa: E731
    root = ET.Element(q("alto"), {f"{{{_XSI}}}schemaLocation":
                                  f"{ALTO_NS} http://www.loc.gov/standards/alto/v4/alto-4-4.xsd"})
    desc = ET.SubElement(root, q("Description"))
    ET.SubElement(desc, q("MeasurementUnit")).text = "pixel"
    src = ET.SubElement(desc, q("sourceImageInformation"))
    ET.SubElement(src, q("fileName")).text = image_filename

    # Tags: one LayoutTag per class, one StructureTag per SSU
    class_tags: Dict[str, str] = {}
    ssu_tags: Dict[str, str] = {}
    for i in range(len(regions)):
        if labels[i] is not None and labels[i] not in class_tags:
            class_tags[labels[i]] = f"tag_class_{len(class_tags) + 1}"
        if ssu[i] is not None and ssu[i] not in ssu_tags:
            ssu_tags[ssu[i]] = f"tag_ssu_{len(ssu_tags) + 1}"
    if class_tags or ssu_tags:
        tags = ET.SubElement(root, q("Tags"))
        for label, tid in class_tags.items():
            ET.SubElement(tags, q("LayoutTag"), ID=tid, LABEL=label)
        for sid, tid in ssu_tags.items():
            ET.SubElement(tags, q("StructureTag"), ID=tid, TYPE="ssu", LABEL=sid)

    layout = ET.SubElement(root, q("Layout"))
    page = ET.SubElement(layout, q("Page"), ID="page_1", PHYSICAL_IMG_NR="1",
                         WIDTH=str(size[0]), HEIGHT=str(size[1]))
    space = ET.SubElement(page, q("PrintSpace"), HPOS="0", VPOS="0",
                          WIDTH=str(size[0]), HEIGHT=str(size[1]))
    for i in _flat_order(regions):
        poly = regions.polygons[i]
        x0, y0 = poly.min(axis=0)
        x1, y1 = poly.max(axis=0)
        element = "TextBlock" if is_text[i] else "Illustration"
        attrs = {"ID": ids[i], "HPOS": _num(x0), "VPOS": _num(y0),
                 "WIDTH": _num(x1 - x0), "HEIGHT": _num(y1 - y0)}
        refs = [class_tags[labels[i]]] if labels[i] is not None else []
        refs += [ssu_tags[ssu[i]]] if ssu[i] is not None else []
        if refs:
            attrs["TAGREFS"] = " ".join(refs)
        el = ET.SubElement(space, q(element), attrs)
        if _rectangle(poly) is None:
            shape = ET.SubElement(el, q("Shape"))
            ET.SubElement(shape, q("Polygon"), POINTS=" ".join(f"{_num(x)},{_num(y)}" for x, y in poly))
        if not is_text[i]:
            continue
        if i in lines_of:
            for k, members in enumerate(lines_of[i], start=1):
                lid = f"{ids[i]}_line_{k}"
                line = ET.SubElement(el, q("TextLine"), {"ID": lid, **_alto_box([words.polygons[j] for j in members])})
                for n, j in enumerate(members):
                    if n:
                        ET.SubElement(line, q("SP"))
                    ET.SubElement(line, q("String"), {"ID": f"{lid}_w{n + 1}", **_alto_box([words.polygons[j]]),
                                                      "CONTENT": words.texts[j]})
            continue
        text = regions.texts[i]
        # A table's rows are its lines
        split = diplomatic_lines or tables[i]
        lines = [line.split() for line in text.split("\n")] if split else [text.split()]
        for k, words in enumerate(w for w in lines if w):
            # No position: only the block's is known, and lines are not made up
            line = ET.SubElement(el, q("TextLine"), ID=f"{ids[i]}_line_{k + 1}")
            for j, word in enumerate(words):
                if j:
                    ET.SubElement(line, q("SP"))
                ET.SubElement(line, q("String"), CONTENT=word)
    n_tables = sum(t and bool(regions.texts[i]) for i, t in enumerate(tables))
    if n_tables:
        warnings.warn(f"ALTO has no tables: {_n(n_tables, 'table')} written as TextBlocks holding the "
                      "table as CSV, one line per row", UserWarning, stacklevel=2)
    return _finish(root, path)


# ---------------------------------------------------------------------------
# DocLang
# ---------------------------------------------------------------------------

DOCLANG_NS = "https://www.doclang.ai/ns/v0"
DOCLANG_VERSION = "0.11"
# DocLang elements a region can become; "chart" is a <picture class="chart">. A class
# that is exactly one of these names becomes it; any other needs an explicit mapping.
_DOCLANG_TEXT_ELEMENTS = {"text", "heading", "page_header", "page_footer", "footnote", "formula", "code"}
_DOCLANG_TARGETS = _DOCLANG_TEXT_ELEMENTS | {"picture", "chart", "table"}
# DocLang's own classes that cannot stand alone (a caption lives in its host's head, a
# marker in a list item): written as <text> with the class as <label>, needing no mapping
_DOCLANG_NESTED = {"caption", "marker"}
_OPC_CT = "http://schemas.openxmlformats.org/package/2006/content-types"
_OPC_RELS = "http://schemas.openxmlformats.org/package/2006/relationships"


def write_doclang(
    pages: Union[TextRegions, Sequence[TextRegions]],
    path: Union[str, Path, None] = None,
    *,
    ssu_ids: Optional[Sequence[Optional[Hashable]]] = None,
    elements: Optional[Dict[str, str]] = None,
) -> str:
    """Write regions as a DocLang document (spec 0.11), one or several pages.

    - Each region becomes the DocLang element its class is mapped to in
      ``elements``; classes are never matched by guessing at their names.
      A class that already is a DocLang element name (``heading``,
      ``page_footer``, ...) becomes that element. Any other text region
      becomes ``<text>`` and any other non-text region ``<picture>``, with a
      warning naming the unmapped classes. The class itself is kept as the
      element's ``<label>`` whenever it differs from the element name, so
      :func:`~mote_error.read_doclang` gives the same classes back.
    - A table (:attr:`TextRegions.is_table`, or a region mapped to
      ``table``) becomes a ``<table>``: its CSV text as a plain grid of
      ``<fcel/>`` cells, or an empty frame if it has no text. Merged cells
      and headers are not written: for those, use the format's own tools. DocLang's ``caption`` and ``marker``
      cannot stand alone, so they become ``<text>`` with their label, with
      no mapping needed.
    - Locations are whole pixels: ``<default_resolution>`` is the first
      page's size, and pages of another size get a ``<page_size>`` in the
      head and a ``resolution`` on each location. DocLang has boxes only,
      so polygons become their bounding boxes.
    - A page with several reading-order groups (METS articles, PAGE
      ``OrderedGroup``\\ s) has each group in a ``<group>``.
    - SSUs go in each element's ``<custom>``, as
      ``<mote:ssu value="X"/>`` in mote_error's own namespace, as the spec
      recommends for shared vocabularies.

    Texts are written exactly. One whose whitespace DocLang would collapse
    (newlines, repeated spaces) goes in ``<content>``, which keeps it
    literally; this claims nothing about lines on the page, which DocLang
    does not record.

    Args:
        pages: One page, or a list of pages separated by ``<page_break/>``.
            Each needs an ``image_size``.
        path: Where to write: a ``.dclx`` path writes a DocLang archive,
            any other a plain DocLang file. None only returns the XML.
        ssu_ids: The SSU of each region, for a single page; defaults to
            each page's ``ssu_ids``.
        elements: Your classes mapped to DocLang, e.g. ``{"Title":
            "heading", "Running head": "page_header", "Photo": "picture"}``.
            Targets are ``text``, ``heading``, ``page_header``,
            ``page_footer``, ``footnote``, ``formula``, ``code``,
            ``picture``, ``chart`` and ``table``. ``picture`` and ``chart``
            hold no text, so mapping a region with text to them is an
            error; a region with text mapped to ``table`` is read as CSV; map a class to ``text`` to keep it as text and
            silence the warning.

    Returns:
        The DocLang XML as a string.
    """
    pages = [pages] if isinstance(pages, TextRegions) else list(pages)
    if not pages:
        raise ValueError("no pages to write")
    elements = dict(elements or {})
    wrong = {c: t for c, t in elements.items() if t not in _DOCLANG_TARGETS}
    if wrong:
        raise ValueError(f"unknown DocLang targets {wrong}; use one of {sorted(_DOCLANG_TARGETS)}")
    unmapped: set = set()
    if ssu_ids is not None and len(pages) > 1:
        raise ValueError("ssu_ids is for a single page; give each page its own ssu_ids instead")
    sizes = [_image_size(p) for p in pages]

    ET.register_namespace("", DOCLANG_NS)
    ET.register_namespace("mote", MOTE_NS)
    q = lambda tag: f"{{{DOCLANG_NS}}}{tag}"  # noqa: E731
    root = ET.Element(q("doclang"), version=DOCLANG_VERSION)
    head = ET.SubElement(root, q("head"))
    ET.SubElement(head, q("default_resolution"), width=str(sizes[0][0]), height=str(sizes[0][1]))
    for n, size in enumerate(sizes, start=1):
        if size != sizes[0]:
            ET.SubElement(head, q("page_size"), page_no=str(n), width=str(size[0]), height=str(size[1]))

    for n, regions in enumerate(pages):
        if n:
            ET.SubElement(root, q("page_break"))
        size = sizes[n]
        own_resolution = size != sizes[0]  # this page's locations state their own resolution
        ssu = _ssu_list(regions, ssu_ids if n == 0 else None)
        is_text = regions.is_text or [True] * len(regions)
        labels = regions.labels or [None] * len(regions)
        tables = regions.is_table or [False] * len(regions)

        def locate(el: ET.Element, poly: np.ndarray) -> None:
            x0, y0 = poly.min(axis=0)
            x1, y1 = poly.max(axis=0)
            for k, v in enumerate((x0, y0, x1, y1)):
                bound = size[k % 2]
                loc = {"value": str(int(min(max(round(float(v)), 0), bound - 1)))}
                if own_resolution:
                    loc["resolution"] = str(bound)
                ET.SubElement(el, q("location"), loc)

        # Containers: a <group> per reading-order group when there are several
        groups = [g for g in (regions.reading_order or []) if g]
        parent_of: Dict[int, ET.Element] = {}
        order = _flat_order(regions)
        group_els: Dict[int, ET.Element] = {}
        if len(groups) > 1:
            placed: set = set()
            for g, members in enumerate(groups):
                for i in members:
                    if i not in placed:
                        placed.add(i)
                        parent_of[i] = group_els.setdefault(g, ET.Element(q("group")))
        opened: set = set()
        for i in order:
            parent = parent_of.get(i, root)
            if parent is not root and id(parent) not in opened:
                root.append(parent)
                opened.add(id(parent))
            label = labels[i]
            text = regions.texts[i]
            if label in elements:
                target = elements[label]
            elif tables[i]:
                target = "table"
            elif label in _DOCLANG_TARGETS - {"chart"}:
                target = label
            else:
                target = "text" if is_text[i] else "picture"
                if label is not None and is_text[i] and label not in _DOCLANG_NESTED:
                    unmapped.add(label)
            if target in ("picture", "chart") and text:
                raise ValueError(
                    f"class {label!r} is mapped to {target!r}, which holds no text, but a region of it has "
                    f"text ({text[:40]!r}); map it to 'text' or another text element")
            element = "picture" if target == "chart" else target
            attrs = {"class": "chart"} if target == "chart" else {}
            is_text_el = target in _DOCLANG_TEXT_ELEMENTS
            el = ET.SubElement(parent, q(element), attrs)
            if label is not None and label != element:
                ET.SubElement(el, q("label"), value=label)
            locate(el, regions.polygons[i])
            if ssu[i] is not None:
                ET.SubElement(ET.SubElement(el, q("custom")), f"{{{MOTE_NS}}}ssu", value=ssu[i])
            if target == "table" and text:
                _otsl(el, text, q)
            elif is_text_el and text:  # body text after the head
                if " ".join(text.split()) == text:  # DocLang's whitespace rules leave it as it is
                    depth = 1 if parent is root else 2
                    el[-1].tail = f"\n{'  ' * (depth + 1)}{text}\n{'  ' * depth}"
                else:  # newlines or repeated spaces: <content> keeps them literally
                    ET.SubElement(el, q("content")).text = text

    if unmapped:
        warnings.warn(
            f"classes {sorted(unmapped)} have no DocLang element, so they were written as <text> with the "
            "class as its <label>. Map them with elements={...} (to 'text' to keep them as text)",
            UserWarning, stacklevel=2)
    ET.indent(root, space="  ")
    xml = '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n"
    if path is not None:
        path = Path(path)
        if path.suffix.lower() == ".dclx":
            _write_dclx(path, xml)
        else:
            path.write_text(xml, encoding="utf-8")
    return xml


def _n(n: int, noun: str) -> str:
    return f"{n} {noun}{'' if n == 1 else 's'}"


def _otsl(el: ET.Element, text: str, q: Any) -> None:
    """A table's CSV text as a plain OTSL grid in ``el``: ``fcel`` (``ecel`` if empty) per
    cell, short rows padded, ``nl`` after each row."""
    import csv
    import io

    rows = list(csv.reader(io.StringIO(text)))
    width = max((len(row) for row in rows), default=0)
    for row in rows:
        for cell in row + [""] * (width - len(row)):
            ET.SubElement(el, q("fcel" if cell else "ecel"))
            if not cell:
                continue
            if " ".join(cell.split()) == cell:
                el[-1].tail = cell
            else:
                ET.SubElement(el, q("content")).text = cell
        ET.SubElement(el, q("nl"))


def _write_dclx(path: Path, xml: str) -> None:
    """A DocLang archive holding just the document, as the reference toolkit packs one."""
    import zipfile

    types = (f'<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="{_OPC_CT}">\n'
             '  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n'
             '  <Override PartName="/document.xml" ContentType="application/vnd.doclang.document+xml"/>\n'
             "</Types>\n")
    rels = (f'<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="{_OPC_RELS}">\n'
            '  <Relationship Id="rId1" Type="http://doclang.ai/ns/package/2026/relationships/document" '
            'Target="document.xml"/>\n</Relationships>\n')
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", types)
        z.writestr("_rels/.rels", rels)
        z.writestr("document.xml", xml)


__all__ = ["write_page_xml", "write_alto", "write_doclang"]
