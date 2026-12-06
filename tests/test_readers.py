"""Tests for the PAGE XML and ALTO readers."""

from pathlib import Path

import numpy as np
import pytest

from mote_error import TextRegions, cev, mote, read_alto, read_alto_pages, read_page_xml

PAGE_2019 = """<?xml version="1.0" encoding="UTF-8"?>
<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15">
  <Page imageFilename="p.png" imageWidth="200" imageHeight="100">
    <ReadingOrder><OrderedGroup id="g1">
      <RegionRefIndexed index="1" regionRef="r2"/>
      <RegionRefIndexed index="0" regionRef="r1"/>
      <RegionRefIndexed index="2" regionRef="s1"/>
    </OrderedGroup></ReadingOrder>
    <TextRegion id="r1" type="heading" custom="readingOrder {index:0;} ssu {id:art1;}">
      <Coords points="10,10 90,10 90,30 10,30"/>
      <TextLine id="l1">
        <Coords points="10,10 90,10 90,30 10,30"/>
        <Word id="w1"><Coords points="10,10 40,10 40,30 10,30"/>
          <TextEquiv index="1"><Unicode>Big</Unicode></TextEquiv>
        </Word>
        <Word id="w2"><Coords points="50,10 90,10 90,30 50,30"/>
          <TextEquiv index="1" conf="0.4"><Unicode>Nevs</Unicode></TextEquiv>
          <TextEquiv index="2" conf="0.9"><Unicode>News</Unicode></TextEquiv>
        </Word>
        <TextEquiv><Unicode>line text is ignored when words have text</Unicode></TextEquiv>
      </TextLine>
    </TextRegion>
    <TextRegion id="r2" type="paragraph" custom="structure {type:paragraph;} ssu {id:art1;}">
      <Coords points="10,40 90,40 90,90 10,90"/>
      <TextLine id="l2"><Coords points="10,40 90,40 90,60 10,60"/>
        <TextEquiv><Unicode>first line</Unicode></TextEquiv></TextLine>
      <TextLine id="l3"><Coords points="10,65 90,65 90,90 10,90"/>
        <TextEquiv><Unicode>second line</Unicode></TextEquiv></TextLine>
    </TextRegion>
    <TextRegion id="r3" type="paragraph">
      <Coords points="110,10 190,10 190,90 150,95 110,90"/>
      <TextEquiv><Unicode>region only</Unicode></TextEquiv>
    </TextRegion>
    <SeparatorRegion id="s1"><Coords points="100,0 101,0 101,100 100,100"/></SeparatorRegion>
  </Page>
</PcGts>"""

PAGE_2010 = """<?xml version="1.0" encoding="UTF-8"?>
<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2010-03-19">
  <Page imageFilename="p.tif" imageWidth="100" imageHeight="50">
    <TextRegion id="TextBlock1" type="paragraph">
      <Coords><Point x="10" y="10"/><Point x="40" y="10"/><Point x="40" y="30"/><Point x="10" y="30"/></Coords>
      <TextEquiv><PlainText>old</PlainText><Unicode>old</Unicode></TextEquiv>
    </TextRegion>
    <TextRegion id="TextBlock2" type="paragraph">
      <TextEquiv><Unicode>no coordinates</Unicode></TextEquiv>
    </TextRegion>
  </Page>
</PcGts>"""


def alto(unit="pixel", page_dims='WIDTH="200" HEIGHT="100"', scale=1):
    """A two-block ALTO page; coordinates are multiplied by ``scale``."""
    s = lambda v: str(v * scale)  # noqa: E731
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<alto xmlns="http://www.loc.gov/standards/alto/ns-v4#">
  <Description><MeasurementUnit>{unit}</MeasurementUnit></Description>
  <Layout><Page ID="p1" {page_dims}><PrintSpace>
    <TextBlock ID="b1" HPOS="{s(10)}" VPOS="{s(10)}" WIDTH="{s(80)}" HEIGHT="{s(40)}">
      <TextLine ID="t1" HPOS="{s(10)}" VPOS="{s(10)}" WIDTH="{s(80)}" HEIGHT="{s(15)}">
        <String ID="s1" CONTENT="Hello" HPOS="{s(10)}" VPOS="{s(10)}" WIDTH="{s(30)}" HEIGHT="{s(15)}"/>
        <SP/>
        <String ID="s2" CONTENT="won" HPOS="{s(50)}" VPOS="{s(10)}" WIDTH="{s(40)}" HEIGHT="{s(15)}"/>
        <HYP CONTENT="-"/>
      </TextLine>
      <TextLine ID="t2" HPOS="{s(10)}" VPOS="{s(30)}" WIDTH="{s(80)}" HEIGHT="{s(15)}">
        <String ID="s3" CONTENT="derful" HPOS="{s(10)}" VPOS="{s(30)}" WIDTH="{s(80)}" HEIGHT="{s(15)}"/>
      </TextLine>
    </TextBlock>
    <ComposedBlock ID="c1">
      <TextBlock ID="b2" HPOS="{s(110)}" VPOS="{s(10)}" WIDTH="{s(80)}" HEIGHT="{s(80)}">
        <TextLine ID="t3" HPOS="{s(110)}" VPOS="{s(10)}" WIDTH="{s(80)}" HEIGHT="{s(15)}">
          <String ID="s4" CONTENT="World" HPOS="{s(110)}" VPOS="{s(10)}" WIDTH="{s(80)}" HEIGHT="{s(15)}"/>
        </TextLine>
      </TextBlock>
    </ComposedBlock>
  </PrintSpace></Page></Layout>
</alto>"""


# ---------------------------------------------------------------------------
# PAGE
# ---------------------------------------------------------------------------


class TestPage:
    def test_regions(self):
        page = read_page_xml(PAGE_2019)
        assert isinstance(page, TextRegions) and len(page) == 3
        assert page.image_size == (200, 100)
        assert page.ids == ["r1", "r2", "r3"]
        assert page.labels == ["heading", "paragraph", "paragraph"]

    def test_text_from_finest_level(self):
        page = read_page_xml(PAGE_2019)
        # words win over the line's own text; the higher-confidence reading wins
        assert page.texts[0] == "Big News"
        assert page.texts[1] == "first line\nsecond line"
        assert page.texts[2] == "region only"
        assert page.text == "Big News\nfirst line\nsecond line\nregion only"

    def test_reading_by_index(self):
        assert read_page_xml(PAGE_2019, reading=1).texts[0] == "Big Nevs"
        # Big has no index 2, so only the second word is read
        assert read_page_xml(PAGE_2019, reading=2).texts[0] == "News"

    def test_levels(self):
        lines = read_page_xml(PAGE_2019, level="line")
        assert lines.texts == ["Big News", "first line", "second line"]
        assert lines.labels is None
        words = read_page_xml(PAGE_2019, level="word")
        assert words.texts == ["Big", "News"]
        with pytest.raises(ValueError, match="level"):
            read_page_xml(PAGE_2019, level="block")

    def test_custom_and_ground_truth(self):
        page = read_page_xml(PAGE_2019)
        ssu = page.custom("ssu", "id")
        assert ssu == ["art1", "art1", None]
        assert page.custom("readingOrder", "index") == ["0", None, None]
        with pytest.warns(UserWarning) as record:
            gt = page.to_ground_truth(ssu)
        messages = " ".join(str(w.message) for w in record)
        assert "1 regions have no SSU id" in messages
        assert "different types" in messages  # art1 holds a heading and a paragraph
        assert gt.ssu_ids.tolist() == [1, 1, 2]
        assert gt.ssu_to_class is None
        assert page.to_ground_truth("per_region").ssu_to_class == {
            1: "heading", 2: "paragraph", 3: "paragraph"}

    def test_repeated_custom_keys(self):
        page = read_page_xml(PAGE_2019.replace(
            'custom="readingOrder {index:0;} ssu {id:art1;}"',
            'custom="structure {type:heading;} structure {type:ssu; id:7;}"'))
        assert page.custom("structure", "id") == ["7", None, None]
        assert page.custom("structure", "type") == ["heading", "paragraph", None]

    def test_attributes_and_reading_order(self):
        page = read_page_xml(PAGE_2019)
        assert page.attribute("type") == ["heading", "paragraph", "paragraph"]
        assert page.source_format == "page"
        # sorted by index; the separator is not a text region; r3 is unreached
        assert page.reading_order == [[0, 1]]
        with pytest.warns(UserWarning, match="no coordinates"):
            assert read_page_xml(PAGE_2010).reading_order is None

    def test_unordered_groups(self):
        # As Europeana Newspapers GT writes it: an unordered root holding ordered
        # articles and unordered adverts, whose refs need not follow the file
        ro = ('<ReadingOrder><UnorderedGroup id="root">'
              '<OrderedGroup id="art"><RegionRefIndexed index="0" regionRef="r2"/>'
              '<RegionRefIndexed index="1" regionRef="r1"/></OrderedGroup>'
              '<UnorderedGroup id="ad"><RegionRef regionRef="s1"/><RegionRef regionRef="r3"/>'
              '</UnorderedGroup></UnorderedGroup></ReadingOrder>')
        xml = PAGE_2019[:PAGE_2019.index("<ReadingOrder>")] + ro + \
            PAGE_2019[PAGE_2019.index("</ReadingOrder>") + len("</ReadingOrder>"):]
        page = read_page_xml(xml)
        # ordered by index; unordered in file order; the separator is not a region
        assert page.reading_order == [[1, 0], [2]]

    def test_predictions(self):
        page = read_page_xml(PAGE_2019)
        preds = page.to_predictions()
        assert not preds.is_boxes  # r3 is a pentagon
        assert preds.labels == ["heading", "paragraph", "paragraph"]
        rects = read_page_xml(PAGE_2019, level="line").to_predictions()
        assert rects.is_boxes
        assert np.allclose(rects.boxes[0], [10, 10, 80, 20])

    def test_page_2010_points_and_missing_coords(self, tmp_path):
        f = tmp_path / "old.xml"
        f.write_text(PAGE_2010)
        with pytest.warns(UserWarning, match="1 TextRegion elements have no coordinates"):
            page = read_page_xml(f)
        assert page.texts == ["old"] and page.image_size == (100, 50)
        assert page.to_predictions().is_boxes

    def test_rescale(self):
        page = read_page_xml(PAGE_2019, level="line", image_size=(400, 200))
        assert page.image_size == (400, 200)
        assert np.allclose(page.to_predictions().boxes[0], [20, 20, 160, 40])

    def test_self_score_is_perfect(self):
        page = read_page_xml(PAGE_2019)
        r = mote(page.to_ground_truth("per_region"), page.to_predictions())
        assert r.mote == pytest.approx(0)
        c = cev(page.text, page.texts, ocr_on_gt=page.text, preds=page.to_predictions())
        assert c.d_total == 0 and c.d_ocr == 0

    def test_not_page(self):
        with pytest.raises(ValueError, match="PAGE XML"):
            read_page_xml("<root/>")


# ---------------------------------------------------------------------------
# ALTO
# ---------------------------------------------------------------------------


class TestAlto:
    def test_lines_without_blocks(self):
        # pdfalto writes TextLines straight into the PrintSpace, with no TextBlocks
        line = ('<TextLine ID="L{i}" HPOS="10" VPOS="{y}" WIDTH="80" HEIGHT="10">'
                '<String CONTENT="line{i}" HPOS="10" VPOS="{y}" WIDTH="80" HEIGHT="10"/></TextLine>')
        loose = "".join(line.format(i=i, y=10 + 20 * i) for i in range(2))
        xml = ('<alto xmlns="http://www.loc.gov/standards/alto/v3/alto.xsd"><Description>'
               '<MeasurementUnit>pixel</MeasurementUnit></Description><Layout>'
               '<Page WIDTH="100" HEIGHT="100"><PrintSpace>{}</PrintSpace></Page></Layout></alto>')
        with pytest.raises(ValueError, match="2 TextLines but no TextBlocks.*level='line'"):
            read_alto(xml.format(loose))
        assert read_alto(xml.format(loose), level="line").texts == ["line0", "line1"]
        block = ('<TextBlock ID="B" HPOS="10" VPOS="60" WIDTH="80" HEIGHT="10">'
                 + line.format(i=9, y=60) + '</TextBlock>')
        with pytest.warns(UserWarning, match="2 TextLines are outside any TextBlock"):
            assert read_alto(xml.format(loose + block)).texts == ["line9"]

    def test_pixel(self):
        page = read_alto(alto())
        assert len(page) == 2 and page.image_size == (200, 100)
        assert page.ids == ["b1", "b2"] and page.labels is None
        assert page.texts == ["Hello won-\nderful", "World"]
        preds = page.to_predictions()
        assert preds.is_boxes
        assert np.allclose(preds.boxes, [[10, 10, 80, 40], [110, 10, 80, 80]])

    def test_levels(self):
        assert read_alto(alto(), level="line").texts == ["Hello won-", "derful", "World"]
        assert read_alto(alto(), level="word").texts == ["Hello", "won", "derful", "World"]

    def test_physical_units_need_image_size(self):
        with pytest.raises(ValueError, match="image_size"):
            read_alto(alto("mm10", 'WIDTH="2000" HEIGHT="1000"', scale=10))

    def test_mm10_scaled_from_page(self):
        page = read_alto(alto("mm10", 'WIDTH="2000" HEIGHT="1000"', scale=10), image_size=(200, 100))
        assert page.image_size == (200, 100)
        assert np.allclose(page.to_predictions().boxes[0], [10, 10, 80, 40])

    def test_inch1200_with_dpi(self):
        # 1200 units per inch at 300 dpi: 4 units per pixel
        page = read_alto(alto("inch1200", 'WIDTH="800" HEIGHT="400"', scale=4), dpi=300)
        assert page.image_size == (200, 100)
        assert np.allclose(page.to_predictions().boxes[0], [10, 10, 80, 40])

    def test_dpi_needed_without_page_dims(self):
        with pytest.raises(ValueError, match="dpi"):
            read_alto(alto("mm10", "", scale=10))

    def test_pixel_rescale(self):
        page = read_alto(alto(), image_size=(400, 200))
        assert np.allclose(page.to_predictions().boxes[0], [20, 20, 160, 80])

    def test_unknown_unit(self):
        with pytest.raises(ValueError, match="MeasurementUnit"):
            read_alto(alto("furlong"))

    def test_multi_page(self):
        two = alto().replace("</Layout>", '<Page ID="p2" WIDTH="100" HEIGHT="50"><PrintSpace>'
                             '<TextBlock ID="b9" HPOS="1" VPOS="1" WIDTH="10" HEIGHT="10"/>'
                             "</PrintSpace></Page></Layout>")
        with pytest.raises(ValueError, match="2 pages.*read_alto_pages"):
            read_alto(two)
        assert read_alto(two, page=1).ids == ["b9"]
        with pytest.raises(ValueError, match="out of range"):
            read_alto(two, page=2)
        pages = read_alto_pages(two)
        assert [p.ids for p in pages] == [["b1", "b2"], ["b9"]]
        assert [p.image_size for p in pages] == [(200, 100), (100, 50)]
        sized = read_alto_pages(two, image_sizes=[(400, 200), (200, 100)])
        assert np.allclose(sized[1].polygons[0][0], [2, 2])
        with pytest.raises(ValueError, match="image_sizes"):
            read_alto_pages(two, image_sizes=[(400, 200)])

    def test_shape_polygon(self):
        warped = alto().replace(
            '<TextBlock ID="b1" HPOS="10" VPOS="10" WIDTH="80" HEIGHT="40">',
            '<TextBlock ID="b1" HPOS="10" VPOS="10" WIDTH="80" HEIGHT="40">'
            '<Shape><Polygon POINTS="10,10 90,14 90,50 10,46"/></Shape>')
        page = read_alto(warped, image_size=(400, 200))
        assert np.allclose(page.polygons[0], [[20, 20], [180, 28], [180, 100], [20, 92]])
        assert not page.to_predictions().is_boxes

    def test_tagrefs_labels(self):
        tagged = alto().replace(
            "<Layout>", '<Tags><OtherTag ID="BT1" LABEL="MainZone"/>'
            '<NamedEntityTag ID="NE1" LABEL="Person"/></Tags><Layout>').replace(
            'ID="b2"', 'ID="b2" TAGREFS="NE1 BT1"')
        page = read_alto(tagged)
        assert page.labels == [None, "MainZone"]  # named entities are not classes
        assert page.source_format == "alto" and page.reading_order is None
        assert page.attribute("TAGREFS") == [None, "NE1 BT1"]

    def test_with_mote_and_cev(self):
        gt_page = read_alto(alto())
        gt = gt_page.to_ground_truth("per_region")
        preds = read_alto(alto(), level="line").to_predictions()
        r = mote(gt, preds)
        assert r.trespass == 0 and r.overlap == 0
        c = cev(gt_page.texts, read_alto(alto(), level="line").texts)
        assert c.d_total == 0  # same characters, regrouped


# ---------------------------------------------------------------------------
# Real data (skipped when the gitignored HNLA2013 files are absent)
# ---------------------------------------------------------------------------

HNLA = Path(__file__).resolve().parent.parent / "data" / "HNLA2013_gt" / "pc-00238292.xml"


@pytest.mark.skipif(not HNLA.exists(), reason="HNLA2013 data not present")
def test_hnla_matches_dataset_loader():
    from mote_error.dataset import HNLA2013Dataset

    page = read_page_xml(HNLA, text_only=True)  # the experiments read text regions only
    ann, _, _ = HNLA2013Dataset(".", ".")._parse_xml(HNLA, "x")
    ref = np.array([[a["x"], a["y"], a["width"], a["height"]] for a in ann])
    assert np.allclose(page.to_predictions().bounding_boxes(), ref)
    assert all(page.texts)
