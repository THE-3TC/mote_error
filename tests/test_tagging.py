"""Tests for tag_ssus, the SSU tagger shared by every reader."""

from pathlib import Path

import pytest

from mote_error import mote, read_alto, read_page_xml, tag_ssus


def region(rid, rtype, x1, y1, x2, y2):
    return (f'<TextRegion id="{rid}" type="{rtype}">'
            f'<Coords points="{x1},{y1} {x2},{y1} {x2},{y2} {x1},{y2}"/>'
            f"<TextEquiv><Unicode>{rid}</Unicode></TextEquiv></TextRegion>")


# A 200 x 100 page with two columns, so the default gap allowance is 1 pixel.
# A headline spans both; column 2 holds a second article whose heading is two
# regions (headline and sub-headline). "lost" is outside the reading order.
REGIONS = [
    ("h1", "heading", 10, 0, 190, 10),
    ("p1", "paragraph", 10, 11, 90, 40),
    ("p2", "paragraph", 10, 41, 90, 60),
    ("p3", "paragraph", 110, 11, 190, 40),
    ("p4", "paragraph", 110, 41, 190, 60),
    ("h2", "heading", 110, 61, 190, 65),
    ("h3", "heading", 110, 66, 190, 70),
    ("p5", "paragraph", 110, 71, 190, 95),
    ("lost", "paragraph", 10, 71, 90, 95),
]
ORDER = ["h1", "p1", "p2", "p3", "p4", "h2", "h3", "p5"]


def page_xml(regions=REGIONS, order=ORDER):
    ro = ""
    if order is not None:
        refs = "".join(f'<RegionRefIndexed index="{i}" regionRef="{r}"/>' for i, r in enumerate(order))
        ro = f'<ReadingOrder><OrderedGroup id="g1">{refs}</OrderedGroup></ReadingOrder>'
    body = "".join(region(*r) for r in regions)
    return ('<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15">'
            f'<Page imageFilename="p.png" imageWidth="200" imageHeight="100">{ro}{body}</Page></PcGts>')


def groups(page, ssu):
    out = {}
    for rid, s in zip(page.ids, ssu):
        out.setdefault(s, []).append(rid)
    return sorted(out.values())


class TestPage:
    def test_grouping(self):
        page = read_page_xml(page_xml())
        ssu = tag_ssus(page)
        assert groups(page, ssu) == sorted([
            ["h1"],            # the class changes after it
            ["p1", "p2"],      # article 1, column 1
            ["p3", "p4"],      # article 1, column 2: p3 is not below p2
            ["h2", "h3"],      # stacked headings of one class
            ["p5"],            # article 2: different class from its heading
            ["lost"],          # not in the reading order
        ])

    def test_gap_splits(self):
        xml = page_xml().replace("10,41 90,41 90,60 10,60", "10,45 90,45 90,60 10,60")
        page = read_page_xml(xml)
        assert ["p1"] in groups(page, tag_ssus(page))  # a 5 pixel gap is over 1%
        assert ["p1", "p2"] in groups(page, tag_ssus(page, max_gap=0.05))

    def test_every_ssu_has_one_class(self):
        page = read_page_xml(page_xml())
        gt = page.to_ground_truth(tag_ssus(page))  # no mixed-class warning
        assert gt.ssu_to_class is not None
        assert mote(gt, page.to_predictions()).mote == pytest.approx(0)

    def test_unordered_group_is_a_group(self):
        # An advert as stacked lines, listed in an UnorderedGroup out of file order
        ad = [("a1", "paragraph", 10, 10, 90, 20), ("a2", "paragraph", 10, 21, 90, 30),
              ("a3", "paragraph", 10, 31, 90, 40)]
        xml = page_xml(ad, order=None).replace(
            '<Page imageFilename="p.png" imageWidth="200" imageHeight="100">',
            '<Page imageFilename="p.png" imageWidth="200" imageHeight="100"><ReadingOrder>'
            '<UnorderedGroup id="ad"><RegionRef regionRef="a3"/><RegionRef regionRef="a1"/>'
            '<RegionRef regionRef="a2"/></UnorderedGroup></ReadingOrder>')
        page = read_page_xml(xml)
        assert groups(page, tag_ssus(page)) == [["a1", "a2", "a3"]]

    def test_no_reading_order_uses_document_order(self):
        page = read_page_xml(page_xml(order=None))
        with pytest.warns(UserWarning, match="no <ReadingOrder>"):
            ssu = tag_ssus(page)
        assert ["p5", "lost"] not in groups(page, ssu)  # different columns
        assert len(set(ssu)) == 6

    def test_lines_have_no_class(self):
        xml = page_xml().replace(
            "<TextEquiv><Unicode>h1</Unicode></TextEquiv>",
            '<TextLine id="t1"><Coords points="10,0 190,0 190,10 10,10"/></TextLine>')
        with pytest.raises(ValueError, match="level='region'"):
            tag_ssus(read_page_xml(xml, level="line"))

    def test_missing_type(self):
        xml = page_xml().replace('id="p5" type="paragraph"', 'id="p5"')
        with pytest.raises(ValueError, match="1 of 8 regions have no class"):
            tag_ssus(read_page_xml(xml))

    def test_any_vocabulary(self):
        xml = page_xml().replace('type="paragraph"', 'type="body"').replace('type="heading"', 'type="title"')
        page = read_page_xml(xml)
        assert groups(page, tag_ssus(page)) == groups(read_page_xml(page_xml()), tag_ssus(read_page_xml(page_xml())))


def alto_lines(tags=None, refs=None):
    """Three lines in one column: a heading line and two body lines."""
    tag_xml = ""
    if tags:
        tag_xml = "<Tags>" + "".join(f'<OtherTag ID="{i}" LABEL="{l}"/>' for i, l in tags.items()) + "</Tags>"
    refs = refs or [None, None, None]
    lines = ""
    for k, (y, ref) in enumerate(zip((10, 25, 40), refs)):
        tr = f' TAGREFS="{ref}"' if ref else ""
        lines += (f'<TextLine ID="l{k}" HPOS="10" VPOS="{y}" WIDTH="80" HEIGHT="15"{tr}>'
                  f'<String CONTENT="w{k}" HPOS="10" VPOS="{y}" WIDTH="80" HEIGHT="15"/></TextLine>')
    return (f'<alto xmlns="http://www.loc.gov/standards/alto/ns-v4#">{tag_xml}'
            '<Layout><Page ID="p1" WIDTH="100" HEIGHT="100"><PrintSpace>'
            f'<TextBlock ID="b1" HPOS="10" VPOS="10" WIDTH="80" HEIGHT="55">{lines}</TextBlock>'
            "</PrintSpace></Page></Layout></alto>")


class TestAlto:
    def test_no_tags_is_an_error(self):
        with pytest.raises(ValueError, match="no TAGREFS.*per_region"):
            tag_ssus(read_alto(alto_lines(), level="line"))

    def test_tagged_lines(self):
        xml = alto_lines({"LT1": "HeadingLine", "LT2": "DefaultLine"}, ["LT1", "LT2", "LT2"])
        page = read_alto(xml, level="line")
        assert groups(page, tag_ssus(page)) == [["l0"], ["l1", "l2"]]

    def test_some_lines_untagged(self):
        xml = alto_lines({"LT2": "DefaultLine"}, [None, "LT2", "LT2"])
        with pytest.raises(ValueError, match="1 of 3 regions have no class"):
            tag_ssus(read_alto(xml, level="line"))

    def test_existing_ssu_attribute(self):
        xml = alto_lines().replace('ID="l1"', 'ID="l1" SSU="a"').replace('ID="l2"', 'ID="l2" SSU="a"')
        assert read_alto(xml, level="line").attribute("SSU") == [None, "a", "a"]


HNLA = Path(__file__).resolve().parent.parent / "data" / "HNLA2013_gt"


@pytest.mark.skipif(not HNLA.exists(), reason="HNLA2013 data not present")
def test_hnla_ssus_are_single_class():
    for f in sorted(HNLA.glob("*.xml"))[:10]:
        page = read_page_xml(f)
        ssu = tag_ssus(page)
        classes = {}
        for s, lab in zip(ssu, page.labels):
            classes.setdefault(s, set()).add(lab)
        assert all(len(c) == 1 for c in classes.values())


BERLIN = Path(__file__).parent / "data" / "europeana" / "pc-00675690.xml"  # CC0


def test_europeana_adverts_join():
    # Real GT: adverts and notices are UnorderedGroups of line-like regions.
    # Only page furniture is left outside the reading order.
    page = read_page_xml(BERLIN, text_only=True)
    grouped = {i for g in page.reading_order for i in g}
    outside = {page.labels[i] for i in range(len(page)) if i not in grouped}
    assert outside <= {"page-number", "header", "caption"}
    ssu = tag_ssus(page)
    assert len(set(ssu)) < len(page)
