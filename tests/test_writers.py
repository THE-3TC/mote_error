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
    words_to_chars,
    GroundTruthChars,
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


# ---------------------------------------------------------------------------
# Positioned words: write_alto(words=...), parent links, words_to_chars
# ---------------------------------------------------------------------------


@pytest.fixture
def blocks():
    # A heading, a picture and a paragraph; the paragraph's box is larger than its words
    return TextRegions.from_dataframe(pd.DataFrame([
        dict(x=90, y=40, width=180, height=40, text="THE NEWS", **{"class": "heading"}, ssu_id="s1"),
        dict(x=300, y=40, width=80, height=80, text="", **{"class": "picture"}, ssu_id=None, is_text=False),
        dict(x=90, y=90, width=200, height=60, text="It was. mill", **{"class": "text"}, ssu_id="s2"),
    ]), image_size=(400, 300))


@pytest.fixture
def words():
    return pd.DataFrame([
        dict(text="THE", x=100, y=50, width=60, height=20, region_index=0, line_index=0),
        dict(text="NEWS", x=170, y=50, width=80, height=20, region_index=0, line_index=0),
        dict(text="It", x=100, y=100, width=20, height=15, region_index=2, line_index=1),
        dict(text="was.", x=130, y=100, width=40, height=15, region_index=2, line_index=1),
        dict(text="mill", x=100, y=120, width=40, height=15, region_index=2, line_index=2),
    ])


class TestAltoWords:
    def test_valid_and_reads_back_at_every_level(self, blocks, words):
        xml = write_alto(blocks, words=TextRegions.from_dataframe(words))
        valid_alto(xml)
        w = read_alto(xml, level="word")
        assert w.texts == list(words.text)
        assert np.allclose(w.to_predictions().bounding_boxes(), words[["x", "y", "width", "height"]].to_numpy())
        assert w.region_index == [0, 0, 2, 2, 2] and w.line_index == [0, 0, 1, 1, 2]
        lines = read_alto(xml, level="line")
        assert lines.texts == ["THE NEWS", "It was.", "mill"] and lines.region_index == [0, 2, 2]
        assert np.allclose(lines.to_predictions().bounding_boxes()[1], [100, 100, 70, 15])  # union of its words
        r = read_alto(xml)
        assert r.labels == ["heading", "picture", "text"] and r.ssu_ids == ["s1", None, "s2"]
        assert r.is_text == [True, False, True]
        assert np.allclose(r.to_predictions().bounding_boxes()[2], [90, 90, 200, 60])  # its own box

    def test_round_trip(self, blocks, words):
        xml = write_alto(blocks, words=TextRegions.from_dataframe(words))
        again = write_alto(read_alto(xml), words=read_alto(xml, level="word"))
        strip = lambda x: x.split("</Description>")[1]  # noqa: E731  (the processing time differs)
        assert strip(again) == strip(xml)

    def test_regions_without_words_keep_their_text(self, blocks, words):
        xml = write_alto(blocks, words=TextRegions.from_dataframe(words[words.region_index == 0]))
        assert read_alto(xml).texts == ["THE NEWS", "", "It was. mill"]
        with pytest.warns(UserWarning, match="3 String elements have no position"):
            assert read_alto(xml, level="word").region_index == [0, 0]  # the rest have no boxes

    def test_differing_text_warns(self, blocks, words):
        words = words.assign(text=["THE", "NEWS", "It", "was", "mill"])
        with pytest.warns(UserWarning, match="text differs from their words"):
            write_alto(blocks, words=TextRegions.from_dataframe(words))

    def test_words_need_parents(self, blocks, words):
        with pytest.raises(ValueError, match="region_index and line_index"):
            write_alto(blocks, words=TextRegions.from_dataframe(words.drop(columns="line_index")))

    @pytest.mark.parametrize("change, match", [
        (dict(region_index=1), "not a text region"),
        (dict(region_index=7), "out of range"),
        (dict(line_index=0), "has words in regions 0 and 2"),
    ])
    def test_bad_parents(self, blocks, words, change, match):
        for k, v in change.items():
            words.loc[4, k] = v
        with pytest.raises(ValueError, match=match):
            write_alto(blocks, words=TextRegions.from_dataframe(words))

    def test_dataframe_round_trip_keeps_parents(self, words):
        w = TextRegions.from_dataframe(words)
        assert w.level == "word"
        back = TextRegions.from_dataframe(w.to_dataframe())
        assert back.region_index == w.region_index and back.line_index == w.line_index
        assert "region_index" not in TextRegions.from_dataframe(words.drop(
            columns=["region_index", "line_index"])).to_dataframe().columns


class TestPageWords:
    def test_valid_and_reads_back_at_every_level(self, blocks, words):
        xml = write_page_xml(blocks, words=TextRegions.from_dataframe(words))
        valid_page(xml)
        w = read_page_xml(xml, level="word")
        assert w.texts == list(words.text)
        assert np.allclose(w.to_predictions().bounding_boxes(), words[["x", "y", "width", "height"]].to_numpy())
        assert w.region_index == [0, 0, 2, 2, 2] and w.line_index == [0, 0, 1, 1, 2]
        lines = read_page_xml(xml, level="line")
        assert lines.texts == ["THE NEWS", "It was.", "mill"] and lines.region_index == [0, 2, 2]
        assert np.allclose(lines.to_predictions().bounding_boxes()[1], [100, 100, 70, 15])  # union of its words
        r = read_page_xml(xml)
        assert r.labels == ["heading", "picture", "text"] and r.ssu_ids == ["s1", None, "s2"]
        assert r.texts == ["THE NEWS", "", "It was.\nmill"]  # positioned lines, one per line
        assert np.allclose(r.to_predictions().bounding_boxes()[2], [90, 90, 200, 60])  # its own box

    def test_round_trip(self, blocks, words):
        xml = write_page_xml(blocks, words=TextRegions.from_dataframe(words))
        again = write_page_xml(read_page_xml(xml), words=read_page_xml(xml, level="word"))
        strip = lambda x: x.split("</Metadata>")[1]  # noqa: E731  (the processing time differs)
        assert strip(again) == strip(xml)

    def test_regions_without_words_have_no_lines(self, blocks, words):
        xml = write_page_xml(blocks, words=TextRegions.from_dataframe(words[words.region_index == 0]))
        assert read_page_xml(xml).texts == ["THE NEWS", "", "It was. mill"]
        assert read_page_xml(xml, level="word").region_index == [0, 0]

    def test_differing_text_warns(self, blocks, words):
        words = words.assign(text=["THE", "NEWS", "It", "was", "mill"])
        with pytest.warns(UserWarning, match="text differs from their words"):
            write_page_xml(blocks, words=TextRegions.from_dataframe(words))

    def test_words_need_parents(self, blocks, words):
        with pytest.raises(ValueError, match="region_index and line_index"):
            write_page_xml(blocks, words=TextRegions.from_dataframe(words.drop(columns="line_index")))

    def test_alto_to_page_keeps_words(self, blocks, words):
        alto = write_alto(blocks, words=TextRegions.from_dataframe(words))
        page = write_page_xml(read_alto(alto), words=read_alto(alto, level="word"))
        for level in ("region", "line", "word"):
            a, p_ = read_alto(alto, level=level), read_page_xml(page, level=level)
            assert a.texts == p_.texts and a.region_index == p_.region_index


class TestParentLinks:
    def test_alto_counts_regions_as_a_region_read_does(self, blocks, words):
        xml = write_alto(blocks, words=TextRegions.from_dataframe(words))
        assert read_alto(xml, level="word").region_index == [0, 0, 2, 2, 2]
        # without the illustration, the paragraph is the second region
        assert read_alto(xml, level="word", text_only=True).region_index == [0, 0, 1, 1, 1]
        assert len(read_alto(xml, text_only=True)) == 2

    def test_page_xml(self):
        def box(x, y, w, h):
            return f'<Coords points="{x},{y} {x + w},{y} {x + w},{y + h} {x},{y + h}"/>'
        xml = f"""<?xml version="1.0"?>
<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15">
<Page imageFilename="p.png" imageWidth="400" imageHeight="300">
 <ImageRegion id="i1">{box(300, 40, 80, 80)}</ImageRegion>
 <TextRegion id="r1">{box(90, 40, 200, 40)}
  <TextLine id="l1">{box(100, 50, 150, 20)}
   <Word id="w1">{box(100, 50, 60, 20)}<TextEquiv><Unicode>THE</Unicode></TextEquiv></Word>
   <Word id="w2">{box(170, 50, 80, 20)}<TextEquiv><Unicode>NEWS</Unicode></TextEquiv></Word>
  </TextLine>
 </TextRegion>
 <TextRegion id="r2">{box(90, 90, 200, 60)}
  <TextLine id="l2">{box(100, 100, 70, 15)}
   <Word id="w3">{box(100, 100, 70, 15)}<TextEquiv><Unicode>It</Unicode></TextEquiv></Word>
  </TextLine>
  <TextLine id="l3">{box(100, 120, 40, 15)}
   <Word id="w4">{box(100, 120, 40, 15)}<TextEquiv><Unicode>mill</Unicode></TextEquiv></Word>
  </TextLine>
 </TextRegion>
</Page></PcGts>"""
        w = read_page_xml(xml, level="word")
        assert w.texts == ["THE", "NEWS", "It", "mill"]
        assert w.region_index == [1, 1, 2, 2] and w.line_index == [0, 0, 1, 2]
        assert read_page_xml(xml, level="word", text_only=True).region_index == [0, 0, 1, 1]
        assert read_page_xml(xml, level="line").region_index == [1, 2, 2]
        assert read_page_xml(xml).region_index is None


class TestWordsToChars:
    def test_table(self, blocks, words):
        w = TextRegions.from_dataframe(words)
        chars = words_to_chars(w, blocks)
        assert "".join(chars.char) == "THENEWSItwas.mill"
        assert list(chars.char_order) == list(range(len(chars)))
        assert chars.word_index.nunique() == 5 and set(chars.region_index) == {0, 2}
        assert list(chars.drop_duplicates("ssu_id").ssu_label) == ["s1", "s2"]
        assert list(chars.drop_duplicates("ssu_id").ssu_class) == ["heading", "text"]
        for j, g in chars.groupby("word_index"):  # each word's characters tile its box exactly
            r = words.iloc[j]
            assert np.isclose(g.x.min(), r.x) and np.isclose((g.x + g.width).max(), r.x + r.width)
            assert np.isclose(g.width.sum(), r.width) and (g.height == r.height).all()

    def test_times_roman_widths(self, blocks, words):
        w = TextRegions.from_dataframe(words)
        tr, un = words_to_chars(w, blocks), words_to_chars(w, blocks, widths="uniform")
        s = tr[tr.word_index == 3].set_index("char").width  # "was."
        assert np.allclose(un[un.word_index == 3].width, 10)  # 40 px shared four ways
        assert s["."] < s["a"] < s["w"] and np.isclose(s["."] / s["a"], 250 / 444)
        caps = tr[tr.word_index == 0].width.to_numpy()  # T, H, E
        assert np.allclose(caps / caps.sum(), np.array([611, 722, 611]) / 1944)

    def test_own_widths_and_accents(self, blocks, words):
        words.loc[2, "text"] = "Ié"  # é takes e's width
        chars = words_to_chars(TextRegions.from_dataframe(words), blocks, widths={"I": 444})
        w = chars[chars.word_index == 2].width.to_numpy()
        assert np.isclose(w[0], w[1])

    def test_from_a_dataframe_with_its_own_ssus(self, words):
        chars = words_to_chars(words.assign(ssu_id=["a", "a", "b", "b", "b"], **{"class": "text"}))
        assert list(chars.drop_duplicates("ssu_id").ssu_label) == ["a", "b"]

    def test_from_alto_and_scored(self, blocks, words):
        xml = write_alto(blocks, words=TextRegions.from_dataframe(words))
        chars = words_to_chars(read_alto(xml, level="word"), read_alto(xml))
        assert chars.ssu_label.tolist()[0] == "s1"
        gtc = GroundTruthChars.from_char_table(chars, image_size=(400, 300))
        assert len(gtc.chars.tokens) == len(chars)

    def test_without_ssus_each_region_is_one(self, words):
        with pytest.warns(UserWarning, match="each of their regions is its own SSU"):
            chars = words_to_chars(words)
        assert list(chars.groupby("region_index").ssu_id.first()) == [1, 2]

    def test_errors(self, blocks, words):
        with pytest.raises(ValueError, match="no SSU and no region"):
            words_to_chars(words.drop(columns=["region_index", "line_index"]))
        with pytest.raises(ValueError, match="no region_index"):
            words_to_chars(words.drop(columns=["region_index", "line_index"]), blocks)
        with pytest.raises(ValueError, match="widths"):
            words_to_chars(words, blocks, widths="serif")
