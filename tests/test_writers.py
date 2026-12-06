"""Tests for the DataFrame converters and the PAGE / ALTO writers.

Written files must validate against the official schemas (stored in
tests/schemas) and read back to the same regions.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mote_error import (
    TextRegions,
    read_alto,
    read_doclang,
    read_page_xml,
    tag_ssus,
    write_alto,
    write_page_xml,
)

etree = pytest.importorskip("lxml.etree")
SCHEMAS = Path(__file__).parent / "schemas"


def _validate(xml: str, schema: str) -> None:
    xsd = etree.XMLSchema(etree.parse(str(SCHEMAS / schema)))
    doc = etree.fromstring(xml.encode("utf-8"))
    if not xsd.validate(doc):
        raise AssertionError("\n".join(str(e) for e in xsd.error_log))


def valid_page(xml):
    _validate(xml, "pagecontent-2019-07-15.xsd")


def valid_alto(xml):
    _validate(xml, "alto-4-4.xsd")


# A page as a project might hold it: classes outside PAGE's vocabulary, a polygon,
# an image, SSU ids that CSV readers turned into floats, confidences.
FRAME = pd.DataFrame({
    "filename": ["p1.png"] * 5,
    "image_width": [1000] * 5,
    "image_height": [800] * 5,
    "x": [10, 10, 10, 500, np.nan],
    "y": [10, 60, 300, 10, np.nan],
    "width": [480, 480, 480, 400, np.nan],
    "height": [40, 230, 200, 300, np.nan],
    "polygon_points": [None, None, None, None, "520,400 980,400 980,700 750,780 520,700"],
    "text": ["Big News", "first line\nsecond line", "Another & <story>", np.nan, "Caption-ish"],
    "class": ["heading", "plain text", "plain text", "figure", "caption"],
    "ssu_id": [1.0, 2.0, 3.0, 4.0, np.nan],
    "confidence": [0.9, 0.8, 0.7, 0.95, np.nan],
})


@pytest.fixture
def page():
    return TextRegions.from_dataframe(FRAME, non_text_classes={"figure"})


class TestDataFrame:
    def test_from_dataframe(self, page):
        assert len(page) == 5 and page.image_size == (1000, 800)
        assert page.texts[3] == "" and page.texts[1] == "first line\nsecond line"
        assert page.labels == ["heading", "plain text", "plain text", "figure", "caption"]
        assert page.is_text == [True, True, True, False, True]   # named in non_text_classes
        assert page.ssu_ids == [1, 2, 3, 4, None]                # 1.0 -> 1
        assert page.polygons[4].shape == (5, 2)
        assert page.attribute("confidence")[0] == "0.9"
        assert page.source_format == "dataframe"

    def test_round_trip(self, page):
        back = TextRegions.from_dataframe(page.to_dataframe(filename="p1.png"))
        assert back.texts == page.texts and back.labels == page.labels
        assert back.ssu_ids == page.ssu_ids and back.is_text == page.is_text
        for a, b in zip(back.polygons, page.polygons):
            np.testing.assert_allclose(a, b)

    def test_to_dataframe_columns(self, page):
        df = page.to_dataframe()
        assert list(df.columns) == ["image_width", "image_height", "id", "x", "y", "width", "height",
                                    "polygon_points", "text", "class", "ssu_id", "is_text", "is_table", "confidence"]
        assert df.loc[4, ["x", "y", "width", "height"]].tolist() == [520, 400, 460, 380]

    def test_column_mapping(self):
        df = FRAME.rename(columns={"text": "gt_text", "filename": "page_id"})
        page = TextRegions.from_dataframe(df, columns={"text": "gt_text", "filename": "page_id"})
        assert page.texts[0] == "Big News"
        with pytest.raises(ValueError, match="unknown standard columns"):
            TextRegions.from_dataframe(df, columns={"words": "gt_text"})

    def test_pages(self):
        two = pd.concat([FRAME, FRAME.assign(filename="p2.png", image_width=500)])
        with pytest.raises(ValueError, match="2 pages"):
            TextRegions.from_dataframe(two)
        pages = TextRegions.pages_from_dataframe(two)
        assert list(pages) == ["p1.png", "p2.png"]
        assert pages["p2.png"].image_size == (500, 800)

    def test_explicit_is_text_and_missing_geometry(self):
        page = TextRegions.from_dataframe(FRAME.assign(is_text=[True, True, True, True, False]))
        assert page.is_text == [True, True, True, True, False]
        with pytest.raises(ValueError, match="row 4 has neither"):
            TextRegions.from_dataframe(FRAME.drop(columns="polygon_points"))

    def test_non_text_classes_never_guessed(self):
        assert TextRegions.from_dataframe(FRAME).is_text == [True] * 5   # "figure" is just a name
        assert TextRegions.from_dataframe(FRAME, non_text_classes="figure").is_text[3] is False
        with pytest.raises(ValueError, match="not both"):
            TextRegions.from_dataframe(FRAME.assign(is_text=True), non_text_classes={"figure"})
        pages = TextRegions.pages_from_dataframe(FRAME.assign(filename="a.jpg"), non_text_classes={"figure"})
        assert pages["a.jpg"].is_text[3] is False

    def test_ssu_ids_used_by_to_ground_truth(self, page):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the caption has no SSU id
            gt = page.to_ground_truth()
        assert gt is not None


def _same(a: TextRegions, b: TextRegions, newlines: bool = True):
    if newlines:
        assert a.texts == b.texts
    else:  # non-diplomatic ALTO: a newline in the text reads back as a space
        assert a.texts == [t.replace("\n", " ") for t in b.texts]
    assert a.labels == b.labels
    assert a.is_text == b.is_text
    assert [None if v is None else str(v) for v in (a.ssu_ids or [None] * len(a))] == \
           [None if v is None else str(v) for v in (b.ssu_ids or [None] * len(b))]
    for p, q in zip(a.polygons, b.polygons):
        np.testing.assert_allclose(p, q, atol=0.5)


class TestPage:
    def test_valid_and_round_trips(self, page, tmp_path):
        xml = write_page_xml(page, tmp_path / "p1.xml", image_filename="p1.png")
        valid_page(xml)
        back = read_page_xml(tmp_path / "p1.xml")
        _same(back, page)
        assert back.image_size == (1000, 800)
        assert back.attribute("type")[1] == "other"     # "plain text" is not a PAGE type
        assert back.reading_order == [[0, 1, 2, 3, 4]]
        assert "imageFilename=\"p1.png\"" in xml

    def test_reading_order_groups(self, page):
        from dataclasses import replace
        grouped = replace(page, reading_order=[[0, 1], [2], [4]])
        xml = write_page_xml(grouped)
        valid_page(xml)
        assert read_page_xml(xml).reading_order == [[0, 1], [2], [4]]

    def test_confidence_and_escaping(self, page):
        xml = write_page_xml(page)
        assert 'conf="0.9"' in xml and "&amp; &lt;story&gt;" in xml

    def test_reserved_characters_in_classes_round_trip(self, page):
        from dataclasses import replace
        odd = ["Byline: author", "a;b {c}", "back\\slash", "figure", "caption"]
        xml = write_page_xml(replace(page, labels=odd))
        assert "\\u003a" in xml and "\\u005c" in xml
        valid_page(xml)
        assert read_page_xml(xml).labels == odd

    def test_needs_image_size(self, page):
        from dataclasses import replace
        with pytest.raises(ValueError, match="image_size"):
            write_page_xml(replace(page, image_size=None))


class TestAlto:
    def test_valid_and_round_trips(self, page, tmp_path):
        xml = write_alto(page, tmp_path / "p1.xml")
        valid_alto(xml)
        back = read_alto(tmp_path / "p1.xml")
        _same(back, page, newlines=False)
        assert back.ids == ["block_1", "block_2", "block_3", "block_4", "block_5"]  # generated: frame has none

    def test_no_line_geometry_is_made_up(self, page):
        xml = write_alto(page)
        assert xml.count("<TextLine") == 4    # one per text block, newline or not
        with pytest.warns(UserWarning, match="4 TextLine elements have no position"):
            assert len(read_alto(xml, level="line")) == 0

    def test_diplomatic_lines(self, page):
        xml = write_alto(page, diplomatic_lines=True)
        valid_alto(xml)
        assert xml.count("<TextLine") == 5
        _same(read_alto(xml), page)            # newlines kept
        with pytest.warns(UserWarning, match="no position"):
            assert len(read_alto(xml, level="line")) == 0

    def test_written_in_reading_order(self, page):
        from dataclasses import replace
        xml = write_alto(replace(page, reading_order=[[2, 0]]))
        valid_alto(xml)
        assert read_alto(xml).texts[:2] == ["Another & <story>", "Big News"]


class TestConversion:
    """Any reader's output can be written, which converts between formats."""

    def test_page_to_alto_and_back(self, page):
        via = read_alto(write_alto(read_page_xml(write_page_xml(page)), diplomatic_lines=True))
        _same(via, page)

    def test_doclang_to_page(self):
        loc = lambda *v: "".join(f'<location value="{x}"/>' for x in v)  # noqa: E731
        doc = (f"<doclang><heading>{loc(0, 0, 256, 50)}Title</heading>"
               f"<text>{loc(0, 55, 256, 200)}Body</text><picture>{loc(300, 0, 500, 200)}</picture></doclang>")
        page = read_doclang(doc, image_size=(1024, 1024))
        xml = write_page_xml(page, ssu_ids=tag_ssus(page))
        valid_page(xml)
        back = read_page_xml(xml)
        assert back.labels == ["heading", "text", "picture"]   # "text" is not a PAGE type: kept via custom
        assert back.is_text == [True, True, False]
        assert len(set(back.ssu_ids)) == 3


HNLA = Path(__file__).resolve().parent.parent / "data" / "HNLA2013_gt"


@pytest.mark.skipif(not HNLA.exists(), reason="HNLA2013 data not present")
def test_hnla_pages_convert_validly():
    import warnings
    files = sorted(HNLA.glob("*.xml"))[:10]
    for f in files:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            page = read_page_xml(f)
        xml = write_page_xml(page)
        valid_page(xml)
        back = read_page_xml(xml)
        assert back.labels == page.labels and back.is_text == page.is_text and back.ids == page.ids
        assert back.texts == page.texts
        if page.reading_order is not None:  # groups kept; each region in its first group only
            seen, expected = set(), []
            for g in page.reading_order:
                g = [i for i in g if i not in seen]
                seen.update(g)
                if g:
                    expected.append(g)
            assert back.reading_order == expected
        valid_alto(write_alto(page))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")              # HNLA classes are not mapped here
            dcl = read_doclang(write_doclang(page))      # DocLang is written in reading order
        order = list(dict.fromkeys([i for g in (page.reading_order or []) for i in g] + list(range(len(page)))))
        assert dcl.labels == [page.labels[i] for i in order]
        assert dcl.texts == [page.texts[i] for i in order]
        assert dcl.is_text == [page.is_text[i] for i in order]


def test_page_ssus_are_native_labels(page):
    from dataclasses import replace
    xml = write_page_xml(replace(page, ssu_ids=["art 1; {x}", 2, 3, 4, None]))
    valid_page(xml)
    assert '<Label type="ssu" value="art 1; {x}" />' in xml   # any characters, no custom grammar
    assert "type:ssu" not in xml
    assert read_page_xml(xml).ssu_ids == ["art 1; {x}", "2", "3", "4", None]


def test_legacy_ssu_forms_are_read_by_hand_only():
    legacy = """<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15">
      <Page imageWidth="100" imageHeight="100">
        <TextRegion id="a" custom="structure {type:ssu; id:7;}"><Coords points="0,0 9,0 9,9 0,9"/></TextRegion>
      </Page></PcGts>"""
    page = read_page_xml(legacy)
    assert page.ssu_ids is None and page.labels is None   # "ssu" is not taken as a class
    assert page.custom("structure", "id") == ["7"]
    alto = read_alto('<alto><Layout><Page WIDTH="9" HEIGHT="9"><PrintSpace>'
                     '<TextBlock ID="b" SSU="5" HPOS="0" VPOS="0" WIDTH="9" HEIGHT="9"/>'
                     '</PrintSpace></Page></Layout></alto>')
    assert alto.ssu_ids is None and alto.attribute("SSU") == ["5"]


# ---------------------------------------------------------------------------
# DocLang
# ---------------------------------------------------------------------------

from mote_error import read_doclang_pages, write_doclang  # noqa: E402


def valid_doclang(xml):
    _validate(xml, "doclang-0.11.xsd")


# FRAME's classes mapped to DocLang
ELEMENTS = {"plain text": "text", "figure": "picture", "caption": "text"}


class TestDocLang:
    def test_valid_and_round_trips(self, page, tmp_path):
        xml = write_doclang(page, tmp_path / "p1.dclg", elements=ELEMENTS)
        valid_doclang(xml)
        back = read_doclang(tmp_path / "p1.dclg")
        assert back.labels == page.labels and back.is_text == page.is_text
        assert back.texts == page.texts             # exact: the newline is kept in <content>
        assert back.ssu_ids == ["1", "2", "3", "4", None]
        assert back.image_size == (1000, 800)
        np.testing.assert_allclose(back.polygons[0], page.polygons[0])
        # The polygon becomes its bounding box
        np.testing.assert_allclose(back.polygons[4], [[520, 400], [980, 400], [980, 780], [520, 780]])

    def test_elements_from_classes(self, page):
        xml = write_doclang(page, elements=ELEMENTS)
        assert "<heading>" in xml and '<label value="plain text" />' in xml
        assert '<picture>\n    <label value="figure" />' in xml
        assert "mote:ssu" in xml
        assert "<content>first line\nsecond line</content>" in xml

    def test_groups_and_pages(self, page, tmp_path):
        from dataclasses import replace
        p1 = replace(page, reading_order=[[0, 1], [2, 3]])
        p2 = replace(page, image_size=(500, 400), polygons=[p / 2 for p in page.polygons], ssu_ids=None)
        xml = write_doclang([p1, p2], tmp_path / "doc.dclx", elements=ELEMENTS)
        valid_doclang(xml)
        assert xml.count("<group>") == 2 and xml.count("<page_break") == 1
        b1, b2 = read_doclang_pages(tmp_path / "doc.dclx")
        assert b1.reading_order == [[0, 1], [2, 3], [4]]   # region 4 was in no group
        assert b2.image_size == (500, 400)                  # from <page_size>
        np.testing.assert_allclose(b2.polygons[0], page.polygons[0] / 2, atol=0.5)
        with pytest.raises(ValueError, match="single page"):
            write_doclang([p1, p2], ssu_ids=[1] * 5)

    def test_tables_and_charts(self, page):
        from dataclasses import replace
        frames = replace(page, labels=["heading", "Table", "Diagram", "figure", "caption"],
                         texts=["Big News", "", "", "", "Caption-ish"],
                         is_text=[True, False, False, False, True])
        xml = write_doclang(frames, elements={**ELEMENTS, "Table": "table", "Diagram": "chart"})
        valid_doclang(xml)
        assert "<table>" in xml and '<picture class="chart">' in xml
        assert "<fcel" not in xml                              # no cells are made up
        back = read_doclang(xml)
        assert back.is_text == frames.is_text and back.labels == ["heading", "Table", "Diagram", "figure", "caption"]

    def test_doclang_reader_output_rewrites(self):
        import importlib.util
        import warnings
        spec = importlib.util.spec_from_file_location("dcl", Path(__file__).parent / "test_doclang.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        DOC = mod.DOC
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pages = read_doclang_pages(DOC)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            xml = write_doclang(pages)                   # DocLang's own classes need no mapping
        valid_doclang(xml)
        again = read_doclang_pages(xml)
        assert [p.labels for p in again] == [p.labels for p in pages]
        assert [p.texts for p in again] == [p.texts for p in pages]
        assert [p.is_table for p in again] == [p.is_table for p in pages]   # tables stay tables

    def test_page_to_doclang(self, page):
        valid_doclang(write_doclang(read_page_xml(write_page_xml(page)), elements=ELEMENTS))

    def test_no_guessing_from_names(self):
        page = TextRegions.from_dataframe(FRAME.assign(**{"class": ["Title", "Header", "foo", "figure", "bar"]}),
                                          non_text_classes={"figure"})
        with pytest.warns(UserWarning, match=r"\['Header', 'Title', 'bar', 'foo'\]"):
            xml = write_doclang(page)
        assert "<heading" not in xml and "<page_header" not in xml   # Title / Header not guessed
        xml = write_doclang(page, elements={"Title": "heading", "Header": "page_header", "foo": "text",
                                            "bar": "footnote"})
        assert "<heading>" in xml and "<page_header>" in xml and "<footnote>" in xml

    def test_impossible_mappings(self, page):
        with pytest.raises(ValueError, match="unknown DocLang targets"):
            write_doclang(page, elements={"heading": "title"})
        with pytest.raises(ValueError, match="holds no text"):
            write_doclang(page, elements={**ELEMENTS, "plain text": "picture"})
