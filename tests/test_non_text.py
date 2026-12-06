"""Non-text regions (images, graphics, tables' frames) are part of the layout, so
every reader includes them by default; ``text_only=True`` leaves them out."""

import pytest

from mote_error import read_alto, read_doclang, read_mets, read_page_xml, tag_ssus


def _pts(x0, y0, x1, y1):
    return f'<Coords points="{x0},{y0} {x1},{y0} {x1},{y1} {x0},{y1}"/>'


PAGE = f"""<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15">
  <Page imageWidth="1000" imageHeight="1000">
    <TextRegion id="t1" type="paragraph">{_pts(0, 0, 480, 100)}
      <TextEquiv><Unicode>para</Unicode></TextEquiv></TextRegion>
    <ImageRegion id="i1">{_pts(0, 105, 480, 300)}</ImageRegion>
    <ImageRegion id="i2">{_pts(0, 305, 480, 500)}</ImageRegion>
    <GraphicRegion id="g1" type="logo">{_pts(520, 0, 1000, 100)}</GraphicRegion>
    <SeparatorRegion id="s1">{_pts(500, 0, 501, 1000)}</SeparatorRegion>
    <NoiseRegion id="n1">{_pts(990, 990, 999, 999)}</NoiseRegion>
    <TableRegion id="tab1">{_pts(520, 200, 1000, 400)}
      <TextRegion id="cell1" type="paragraph">{_pts(520, 200, 760, 400)}
        <TextEquiv><Unicode>cell</Unicode></TextEquiv></TextRegion>
    </TableRegion>
    <TableRegion id="tab2">{_pts(520, 500, 1000, 700)}</TableRegion>
  </Page>
</PcGts>"""


class TestPage:
    def test_non_text_regions_included_by_default(self):
        page = read_page_xml(PAGE)
        assert page.ids == ["t1", "i1", "i2", "g1", "tab1", "tab2"]   # a table is one region, cells and all
        assert page.labels == ["paragraph", "image", "image", "graphic", "table", "table"]
        assert page.is_text == [True, False, False, False, True, False]  # tab2 is an empty frame
        assert page.texts[1] == ""
        assert page.attribute("type")[3] == "logo"
        assert page.text == "para\ncell"

    def test_text_only(self):
        page = read_page_xml(PAGE, text_only=True)
        assert page.ids == ["t1", "tab1"]

    def test_lines_have_no_images(self):
        assert len(read_page_xml(PAGE, level="line")) == 0

    def test_stacked_images_are_separate_ssus(self):
        page = read_page_xml(PAGE)
        with pytest.warns(UserWarning, match="ReadingOrder"):
            ssu = tag_ssus(page)
        assert len(set(ssu)) == len(page)   # i1 and i2 touch but never merge
        page.to_ground_truth(ssu)


def _alto(blocks):
    return f"""<alto xmlns="http://www.loc.gov/standards/alto/ns-v4#">
  <Tags><LayoutTag ID="LT1" LABEL="photo"/><LayoutTag ID="LT2" LABEL="body"/></Tags>
  <Layout><Page ID="P" WIDTH="1000" HEIGHT="1000"><PrintSpace>{blocks}</PrintSpace></Page></Layout>
</alto>"""


ALTO = _alto(
    '<TextBlock ID="TB1" TAGREFS="LT2" HPOS="0" VPOS="0" WIDTH="480" HEIGHT="100">'
    '<TextLine HPOS="0" VPOS="0" WIDTH="480" HEIGHT="100"><String CONTENT="words"/></TextLine></TextBlock>'
    '<Illustration ID="IL1" HPOS="0" VPOS="105" WIDTH="480" HEIGHT="300"/>'
    '<Illustration ID="IL2" TAGREFS="LT1" HPOS="0" VPOS="410" WIDTH="480" HEIGHT="300"/>'
    '<GraphicalElement ID="GE1" HPOS="520" VPOS="0" WIDTH="480" HEIGHT="10"/>'
)


class TestAlto:
    def test_illustrations_included(self):
        page = read_alto(ALTO)
        # GE1, a GraphicalElement, is a separator in ALTO, so not a region
        assert page.ids == ["TB1", "IL1", "IL2"]
        assert page.labels == ["body", "illustration", "photo"]
        assert page.is_text == [True, False, False]
        assert page.texts == ["words", "", ""]

    def test_text_only_and_lines(self):
        assert read_alto(ALTO, text_only=True).ids == ["TB1"]
        assert len(read_alto(ALTO, level="line")) == 1

    def test_no_text_classes_still_explained(self):
        page = read_alto(ALTO.replace(' TAGREFS="LT2"', ""))
        with pytest.raises(ValueError, match="TAGREFS"):
            tag_ssus(page)


def test_mets_classes_illustrations(tmp_path):
    (tmp_path / "p1.xml").write_text(ALTO)
    (tmp_path / "mets.xml").write_text("""<mets xmlns="http://www.loc.gov/METS/" xmlns:xlink="http://www.w3.org/1999/xlink">
  <fileSec><fileGrp USE="ALTO"><file ID="A1"><FLocat xlink:href="p1.xml"/></file></fileGrp></fileSec>
  <structMap TYPE="LOGICAL"><div TYPE="ARTICLE">
    <div TYPE="PARAGRAPH"><fptr><area FILEID="A1" BEGIN="TB1"/></fptr></div>
    <div TYPE="ILLUSTRATION"><fptr><area FILEID="A1" BEGIN="IL1"/></fptr></div>
  </div></structMap>
</mets>""")
    page = read_mets(tmp_path / "mets.xml")
    # TAGREFS first, then the METS div TYPE, then the non-text kind
    assert page.labels == ["body", "ILLUSTRATION", "photo"]
    assert page.reading_order == [[0, 1]]
    assert read_mets(tmp_path / "mets.xml", text_only=True).ids == ["TB1"]


def test_doclang_text_only():
    loc = "".join(f'<location value="{v}"/>' for v in (0, 0, 100, 100))
    doc = f"<doclang><picture>{loc}</picture><text>{loc}Hi</text></doclang>"
    assert read_doclang(doc).labels == ["picture", "text"]
    assert read_doclang(doc, text_only=True).labels == ["text"]
