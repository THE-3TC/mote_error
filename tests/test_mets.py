"""Tests for the METS/ALTO reader.

The fixture is synthetic, following the common newspaper layout (Europeana
Newspapers / CCS docWorks style): one ALTO file per page, a physical
structMap for page order and a logical structMap listing each article's
blocks by ALTO ID.
"""

from pathlib import Path

import pytest

from mote_error import read_alto, read_mets, read_mets_pages, tag_ssus


def _alto(blocks: str) -> str:
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<alto xmlns="http://www.loc.gov/standards/alto/ns-v3#">
  <Description><MeasurementUnit>pixel</MeasurementUnit></Description>
  <Layout><Page ID="P" WIDTH="1000" HEIGHT="1000"><PrintSpace>
{blocks}
  </PrintSpace></Page></Layout>
</alto>"""


def _block(bid: str, x: int, y: int, w: int, h: int, text: str, line_id: str = "") -> str:
    lid = f' ID="{line_id}"' if line_id else ""
    return (f'<TextBlock ID="{bid}" HPOS="{x}" VPOS="{y}" WIDTH="{w}" HEIGHT="{h}">'
            f'<TextLine{lid} HPOS="{x}" VPOS="{y}" WIDTH="{w}" HEIGHT="{h}">'
            f'<String CONTENT="{text}" HPOS="{x}" VPOS="{y}" WIDTH="{w}" HEIGHT="{h}"/>'
            f'</TextLine></TextBlock>')


# Page 1. A running head in no article; article 1 has a heading, two stacked
# paragraphs in the left column and one in the right column; article 2 is a
# ComposedBlock whose first paragraph touches article 1's last one.
ALTO_P1 = _alto("\n".join([
    _block("P1_TB0", 0, 0, 1000, 40, "Running head"),
    _block("P1_TB1", 0, 100, 480, 50, "Headline"),
    _block("P1_TB2", 0, 155, 480, 245, "para one"),
    _block("P1_TB3", 0, 405, 480, 195, "para two"),
    _block("P1_TB4", 520, 155, 480, 245, "para three"),
    '<ComposedBlock ID="P1_CB1" HPOS="0" VPOS="605" WIDTH="480" HEIGHT="195">',
    _block("P1_TB5", 0, 605, 480, 95, "other article"),
    _block("P1_TB6", 0, 705, 480, 95, "other article continued"),
    "</ComposedBlock>",
]))

# Page 2. Article 1 continues: one block referenced directly, one through its line.
ALTO_P2 = _alto("\n".join([
    _block("P2_TB1", 0, 100, 480, 100, "continued"),
    _block("P2_TB2", 0, 205, 480, 100, "end", line_id="P2_TL2"),
]))

METS = """<?xml version="1.0" encoding="UTF-8"?>
<mets:mets xmlns:mets="http://www.loc.gov/METS/" xmlns:xlink="http://www.w3.org/1999/xlink">
  <mets:fileSec>
    <mets:fileGrp USE="IMAGE">
      <mets:file ID="IMG00001" MIMETYPE="image/tiff"><mets:FLocat LOCTYPE="URL" xlink:href="img/0001.tif"/></mets:file>
      <mets:file ID="IMG00002" MIMETYPE="image/tiff"><mets:FLocat LOCTYPE="URL" xlink:href="img/0002.tif"/></mets:file>
    </mets:fileGrp>
    <mets:fileGrp USE="TEXT">
      <mets:file ID="ALTO00001" MIMETYPE="text/xml"><mets:FLocat LOCTYPE="URL" xlink:href="file://alto/0001.xml"/></mets:file>
      <mets:file ID="ALTO00002" MIMETYPE="text/xml"><mets:FLocat LOCTYPE="URL" xlink:href="alto/0002.xml"/></mets:file>
    </mets:fileGrp>
  </mets:fileSec>
  <mets:structMap TYPE="PHYSICAL">
    <mets:div TYPE="Newspaper">
      <mets:div TYPE="page" ORDER="2"><mets:fptr FILEID="IMG00002"/><mets:fptr FILEID="ALTO00002"/></mets:div>
      <mets:div TYPE="page" ORDER="1"><mets:fptr FILEID="IMG00001"/><mets:fptr FILEID="ALTO00001"/></mets:div>
    </mets:div>
  </mets:structMap>
  <mets:structMap TYPE="LOGICAL">
    <mets:div TYPE="Newspaper"><mets:div TYPE="ISSUE"><mets:div TYPE="CONTENT">
      <mets:div TYPE="ARTICLE" ID="ART1">
        <mets:div TYPE="HEADING">
          <mets:fptr><mets:area FILEID="ALTO00001" BEGIN="P1_TB1" BETYPE="IDREF"/></mets:fptr>
        </mets:div>
        <mets:div TYPE="BODY">
          <mets:fptr><mets:seq>
            <mets:area FILEID="ALTO00001" BEGIN="P1_TB2" BETYPE="IDREF"/>
            <mets:area FILEID="ALTO00001" BEGIN="P1_TB3" BETYPE="IDREF"/>
            <mets:area FILEID="ALTO00001" BEGIN="P1_TB4" BETYPE="IDREF"/>
            <mets:area FILEID="ALTO00002" BEGIN="P2_TB1" BETYPE="IDREF"/>
            <mets:area FILEID="ALTO00002" BEGIN="P2_TL2" BETYPE="IDREF"/>
            <mets:area FILEID="ALTO00002" BEGIN="P2_TB99" BETYPE="IDREF"/>
          </mets:seq></mets:fptr>
        </mets:div>
      </mets:div>
      <mets:div TYPE="ARTICLE" ID="ART2">
        <mets:div TYPE="BODY">
          <mets:fptr><mets:area FILEID="ALTO00001" BEGIN="P1_CB1" BETYPE="IDREF"/></mets:fptr>
        </mets:div>
      </mets:div>
    </mets:div></mets:div></mets:div>
  </mets:structMap>
</mets:mets>"""


@pytest.fixture
def mets_path(tmp_path: Path) -> Path:
    (tmp_path / "alto").mkdir()
    (tmp_path / "alto" / "0001.xml").write_text(ALTO_P1)
    (tmp_path / "alto" / "0002.xml").write_text(ALTO_P2)
    path = tmp_path / "mets.xml"
    path.write_text(METS)
    return path


def test_pages_follow_physical_order(mets_path):
    with pytest.warns(UserWarning, match="1 METS areas point to IDs not found"):
        pages = read_mets_pages(mets_path)
    assert [len(p) for p in pages] == [7, 2]
    assert pages[0].ids[0] == "P1_TB0"
    assert all(p.source_format == "mets" for p in pages)
    assert pages[0].image_size == (1000, 1000)


def test_articles_become_reading_order_groups(mets_path):
    page = read_mets(mets_path, page=0)
    idx = {rid: i for i, rid in enumerate(page.ids)}
    assert page.reading_order == [
        [idx["P1_TB1"], idx["P1_TB2"], idx["P1_TB3"], idx["P1_TB4"]],
        [idx["P1_TB5"], idx["P1_TB6"]],  # through the ComposedBlock
    ]
    assert page.labels == [None, "HEADING", "BODY", "BODY", "BODY", "BODY", "BODY"]


def test_tag_ssus_splits_articles_and_never_joins_them(mets_path):
    page = read_mets(mets_path, page=0)
    ssu = dict(zip(page.ids, tag_ssus(page)))
    assert ssu["P1_TB2"] == ssu["P1_TB3"]          # stacked paragraphs of one article
    assert ssu["P1_TB1"] != ssu["P1_TB2"]          # class change
    assert ssu["P1_TB4"] != ssu["P1_TB3"]          # column break
    assert ssu["P1_TB5"] == ssu["P1_TB6"]
    assert ssu["P1_TB5"] != ssu["P1_TB3"]          # touching, but another article
    assert len(set(ssu.values())) == 5             # running head is its own SSU
    gt = page.to_ground_truth(tag_ssus(page))
    assert gt is not None


def test_article_spans_pages_and_line_refs_map_to_their_block(mets_path):
    with pytest.warns(UserWarning, match="P2_TB99|IDs not found"):
        page = read_mets(mets_path, page=1)
    assert page.reading_order == [[0, 1]]
    assert len(set(tag_ssus(page))) == 1


def test_line_level_expands_block_refs(mets_path):
    page = read_mets(mets_path, page=0, level="line")
    assert len(page) == 7
    assert [len(g) for g in page.reading_order] == [4, 2]


def test_page_required_for_multipage(mets_path):
    with pytest.raises(ValueError, match="2 pages"):
        read_mets(mets_path)
    with pytest.raises(ValueError, match="out of range"):
        read_mets(mets_path, page=2)


def test_article_types(mets_path):
    page = read_mets(mets_path, page=0, article_types="article")  # case ignored
    assert len(page.reading_order) == 2
    with pytest.raises(ValueError, match="'BODY', 'CONTENT', 'HEADING'"):
        read_mets(mets_path, page=0, article_types="STORY")
    # CONTENT holds both articles, so they merge into one group
    page = read_mets(mets_path, page=0, article_types=("CONTENT",))
    assert len(page.reading_order) == 1


def test_no_logical_structmap(tmp_path):
    (tmp_path / "alto").mkdir()
    (tmp_path / "alto" / "0001.xml").write_text(ALTO_P1)
    start, end = METS.index('<mets:structMap TYPE="LOGICAL">'), METS.index("</mets:mets>")
    mets = METS[:start] + METS[end:]
    mets = mets.replace('<mets:file ID="ALTO00002" MIMETYPE="text/xml"><mets:FLocat LOCTYPE="URL" '
                        'xlink:href="alto/0002.xml"/></mets:file>', "")
    (tmp_path / "mets.xml").write_text(mets)
    with pytest.warns(UserWarning, match="no logical structMap"):
        page = read_mets(tmp_path / "mets.xml")
    assert page.reading_order is None and page.labels is None


def test_not_mets():
    with pytest.raises(ValueError, match="METS"):
        read_mets("<root/>")


def test_alto_group_wins_over_other_xml(tmp_path):
    # As the National Library of Scotland writes them: a remote, non-ALTO OCR
    # XML is linked before the local ALTO, and neither group's USE is a plain name
    (tmp_path / "alto").mkdir()
    (tmp_path / "alto" / "0001.xml").write_text(ALTO_P2)
    xml = """<mets xmlns="http://www.loc.gov/METS/" xmlns:xlink="http://www.w3.org/1999/xlink">
      <fileSec>
        <fileGrp USE="OCR transcription xml files">
          <file ID="OCR1" MIMETYPE="application/xml"><FLocat LOCTYPE="URL" xlink:href="https://example.org/1.xml"/></file>
        </fileGrp>
        <fileGrp USE="Alto transcription xml files">
          <file ID="ALTO1" MIMETYPE="application/xml"><FLocat LOCTYPE="URL" xlink:href="file://./alto/0001.xml"/></file>
        </fileGrp>
      </fileSec>
      <structMap TYPE="PHYSICAL"><div TYPE="ISSUE">
        <div TYPE="PAGE" ORDER="1"><fptr FILEID="OCR1"/><fptr FILEID="ALTO1"/></div>
      </div></structMap>
    </mets>"""
    path = tmp_path / "mets.xml"
    path.write_text(xml)
    with pytest.warns(UserWarning, match="no logical structMap"):
        page = read_mets(path)
    assert page.ids == ["P2_TB1", "P2_TB2"]


NLS = Path(__file__).parent / "data" / "nls"  # real NLS METS/ALTO, see its README


def test_nls_issue():
    alto = NLS / "alto" / "136998982.34.xml"
    with pytest.raises(ValueError, match="no TextBlocks"):
        read_alto(alto)
    with pytest.warns(UserWarning, match="no logical structMap"):
        page = read_mets(NLS / "135908743-mets.xml", page=0, level="line")
    assert page.texts == read_alto(alto, level="line").texts   # the local ALTO, not the remote XML
    assert len(page) == 237 and page.image_size == (2789, 4333)


SPIRITUALIST = Path(__file__).parents[1] / "src/mote_error/assets/spiritualist_p15"


def _partition(ids):
    seen = {}
    return [seen.setdefault(i, len(seen)) for i in ids]


def test_spiritualist_mets_is_valid():
    from lxml import etree
    xsd = etree.XMLSchema(etree.parse(str(Path(__file__).parent / "schemas" / "mets-1.12.1.xsd")))
    doc = etree.parse(str(SPIRITUALIST / "mets.xml"))
    assert xsd.validate(doc), "\n".join(str(e) for e in xsd.error_log)


def test_spiritualist_mets_stories():
    """Hand-grouped stories: one feature in five sections, the running head in none.
    tag_ssus splits at every column anyway, so the SSUs are the ALTO's."""
    alto = read_alto(SPIRITUALIST / "ground_truth.xml")
    feature = read_mets(SPIRITUALIST / "mets.xml")
    sections = read_mets(SPIRITUALIST / "mets.xml", article_types="SECTION")
    for page in (feature, sections):
        assert page.texts == alto.texts and page.labels == alto.labels
        assert _partition(tag_ssus(page)) == _partition(alto.ssu_ids)
    assert [len(g) for g in feature.reading_order] == [58]
    assert [len(g) for g in sections.reading_order] == [2, 39, 8, 6, 3]
    in_a_story = {r for g in feature.reading_order for r in g}
    assert not {0, 1, 2} & in_a_story   # the running head
