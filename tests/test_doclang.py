"""Tests for the DocLang reader (spec v0.11)."""

import io
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mote_error import read_doclang, read_doclang_pages, tag_ssus


def loc(x0, y0, x1, y1, res=None):
    r = f' resolution="{res}"' if res else ""
    return "".join(f'<location value="{v}"{r}/>' for v in (x0, y0, x1, y1))


DOC = f"""<?xml version="1.0" encoding="UTF-8"?>
<doclang xmlns="https://www.doclang.ai/ns/v0" version="0.11">
  <head>
    <title>Test</title>
    <default_resolution width="1000" height="1000"/>
    <page_size width="2000" height="3000"/>
  </head>
  <page_header><layer value="furniture"/>{loc(0, 0, 1000, 30)}Running head</page_header>
  <heading level="1">{loc(0, 50, 480, 100)}Big <bold>News</bold></heading>
  <text>
    {loc(0, 105, 480, 300)}
    Water (H<subscript>2</subscript>O) is <bold>clear </bold>
    <italic> and odorless</italic>.
    This keeps <content>two  spaces</content> as written.
  </text>
  <text><thread thread_id="1"/>{loc(0, 305, 480, 500)}first column con-</text>
  <text><thread thread_id="1"/>{loc(520, 50, 1000, 200)}tinues in the second.</text>
  <picture>
    {loc(520, 250, 1000, 600)}
    <caption>{loc(520, 610, 1000, 650)}FIG. 1. A <formula>x^2</formula> plot</caption>
    <src uri="fig1.png"/>
  </picture>
  <table>
    {loc(0, 700, 1000, 900)}
    <caption>Unlocated caption</caption>
    <ched/>Method<ched/>Accuracy<nl/>
    <fcel/><text>{loc(0, 750, 500, 800)}Baseline</text><fcel/>0.8<nl/>
  </table>
  <list>
    <ldiv><marker>1.</marker></ldiv>
    <text>
      {loc(0, 910, 1000, 940)}
      Outer item
      <list>
        <ldiv/>
        <text>{loc(50, 945, 1000, 970)}Inner item</text>
      </list>
    </text>
  </list>
  <text>No location here</text>
  <page_footer>{loc(500, 980, 1000, 999)}Page 1</page_footer>
  <page_break/>
  <text><thread thread_id="2"/>{loc(0, 0, 256, 128, res=512)}Second page</text>
</doclang>"""


def page0():
    with pytest.warns(UserWarning, match="3 DocLang elements have text but no location"):
        return read_doclang(DOC, page=0)


def test_regions_classes_and_text():
    page = page0()
    assert page.labels == ["page_header", "heading", "text", "text", "text", "picture", "caption",
                           "table", "text", "text", "page_footer"]
    assert page.texts[5] == "" and page.is_text[5] is False
    assert page.texts[1] == "Big News"
    # The spec's own whitespace example
    assert page.texts[2] == "Water (H2O) is clear and odorless. This keeps two  spaces as written."
    assert page.texts[6] == "FIG. 1. A x^2 plot"
    assert page.texts[7] == "Method,Accuracy\nBaseline,0.8"   # located cell stays in its table, as CSV
    assert page.is_table[7] and sum(page.is_table) == 1
    assert page.texts[8] == "Outer item"                       # nested located item is its own region
    assert page.texts[9] == "Inner item"
    assert page.source_format == "doclang"
    assert page.reading_order == [list(range(11))]


def test_coordinates_scale_to_page_size():
    page = page0()
    assert page.image_size == (2000, 3000)
    np.testing.assert_allclose(page.polygons[1], [[0, 150], [960, 150], [960, 300], [0, 300]])


def test_image_size_and_per_location_resolution():
    with pytest.warns(UserWarning, match="no location"):
        pages = read_doclang_pages(DOC, image_sizes=[(1000, 1000), (1024, 512)])
    assert pages[0].image_size == (1000, 1000)
    np.testing.assert_allclose(pages[1].polygons[0], [[0, 0], [512, 0], [512, 128], [0, 128]])


def test_attributes_threads_and_layers():
    page = page0()
    assert page.attribute("thread_id")[3:5] == ["1", "1"]
    assert page.attribute("layer")[0] == "furniture"
    assert page.attribute("level")[1] == "1"


def test_tag_ssus_splits_columns_and_classes():
    page = page0()
    ssu = tag_ssus(page)
    assert ssu[2] == ssu[3]            # stacked paragraphs
    assert ssu[1] != ssu[2]            # heading vs text
    assert ssu[4] != ssu[3]            # same thread, but a column break
    page.to_ground_truth(ssu)          # builds without error


def test_page_selection_errors():
    with pytest.raises(ValueError, match="2 pages"):
        read_doclang(DOC)
    with pytest.raises(ValueError, match="out of range"):
        read_doclang(DOC, page=5)
    with pytest.raises(ValueError, match="not <doclang>"):
        read_doclang("<alto/>")


def test_default_grid_without_sizes():
    page = read_doclang(f"<doclang><text>{loc(0, 0, 256, 512)}Hi</text></doclang>")
    assert page.image_size == (512, 512)
    np.testing.assert_allclose(page.polygons[0], [[0, 0], [256, 0], [256, 512], [0, 512]])


def test_archive_uses_page_images(tmp_path):
    doc = f"<doclang><text>{loc(0, 0, 256, 256)}One</text><page_break/><text>{loc(0, 0, 512, 512)}Two</text></doclang>"
    rels = ('<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="r1" Type="http://doclang.ai/ns/package/2026/relationships/document" '
            'Target="/doc/main.xml"/></Relationships>')
    png = io.BytesIO()
    Image.new("RGB", (2000, 1000)).save(png, format="PNG")
    path = tmp_path / "doc.dclx"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("[Content_Types].xml", "<Types/>")
        z.writestr("_rels/.rels", rels)
        z.writestr("doc/main.xml", doc)
        z.writestr("pages/1.png", png.getvalue())
    pages = read_doclang_pages(path)
    assert pages[0].image_size == (2000, 1000)
    np.testing.assert_allclose(pages[0].polygons[0], [[0, 0], [1000, 0], [1000, 500], [0, 500]])
    assert pages[1].image_size == (512, 512)   # no image for page 2: the grid
    assert pages[1].texts == ["Two"]


GRANITE = Path(__file__).parent / "data" / "granite" / "0015_p015.dclg"  # real model output


def test_granite_docling_page():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        page = read_doclang(GRANITE, image_size=(2479, 3508))
    assert len(page) == 65
    assert set(page.labels) == {"text", "heading", "page_header"}
    assert page.texts[:2] == ["DEC. 3, 1869.", "THE SPIRITUALIST."]
    xs = np.concatenate([p[:, 0] for p in page.polygons])
    ys = np.concatenate([p[:, 1] for p in page.polygons])
    assert xs.min() >= 0 and xs.max() <= 2479 and ys.min() >= 0 and ys.max() <= 3508
    assert xs.max() > 2000 and ys.max() > 3000          # scaled from the grid, not left on it
    assert len(set(tag_ssus(page))) < len(page)
