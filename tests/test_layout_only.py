"""Pure layout files (no text content) work end to end: MOTe needs only
geometry and SSUs, and classes come from the file, not its text."""

import warnings

import pytest

from mote_error import mote, read_alto, read_doclang, read_page_xml, tag_ssus

PAGE = """<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15">
  <Page imageWidth="100" imageHeight="100">
    <TextRegion id="a" type="paragraph"><Coords points="0,0 50,0 50,20 0,20"/></TextRegion>
    <TextRegion id="b" type="paragraph"><Coords points="0,21 50,21 50,40 0,40"/></TextRegion>
    <ImageRegion id="i"><Coords points="60,0 99,0 99,40 60,40"/></ImageRegion>
  </Page>
</PcGts>"""

ALTO = """<alto><Tags><LayoutTag ID="L" LABEL="paragraph"/></Tags>
  <Layout><Page WIDTH="100" HEIGHT="100"><PrintSpace>
    <TextBlock ID="a" TAGREFS="L" HPOS="0" VPOS="0" WIDTH="50" HEIGHT="20"/>
    <TextBlock ID="b" TAGREFS="L" HPOS="0" VPOS="21" WIDTH="50" HEIGHT="19"/>
  </PrintSpace></Page></Layout></alto>"""


def _loc(*v):
    return "".join(f'<location value="{x}"/>' for x in v)


DOCLANG = (f"<doclang><text>{_loc(0, 0, 256, 100)}</text><text>{_loc(0, 105, 256, 200)}</text>"
           f"<picture>{_loc(300, 0, 500, 200)}</picture></doclang>")


@pytest.mark.parametrize("read, source, n_regions, n_ssus, is_text", [
    (read_page_xml, PAGE, 3, 2, [True, True, False]),
    (read_alto, ALTO, 2, 1, [True, True]),
    (read_doclang, DOCLANG, 3, 2, [True, True, False]),
])
def test_layout_only_files(read, source, n_regions, n_ssus, is_text):
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no skipped-text or missing-class warnings
        page = read(source)
    assert len(page) == n_regions
    assert page.texts == [""] * n_regions and page.text == ""
    assert page.is_text == is_text      # from the element type, not the content
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*no <ReadingOrder>")
        ssu = tag_ssus(page)
    assert len(set(ssu)) == n_ssus       # stacked paragraphs share an SSU; images stand alone
    result = mote(page.to_ground_truth(ssu), page.to_predictions())
    assert result.mote == pytest.approx(0.0)


def test_no_text_and_no_classes_needs_ssu_ids():
    page = read_alto(ALTO.replace(' TAGREFS="L"', ""))
    with pytest.raises(ValueError, match="TAGREFS"):
        tag_ssus(page)
    gt = page.to_ground_truth("per_region")
    assert mote(gt, page.to_predictions()).mote == pytest.approx(0.0)
