"""A table is one region and one SSU, its text the table as CSV. Cell structure is read
only to lay out that text; writers keep the CSV, not the cells."""

import warnings
from pathlib import Path

import pandas as pd
import pytest

from mote_error import (
    TextRegions,
    mote,
    read_alto,
    read_doclang,
    read_page_xml,
    tag_ssus,
    write_alto,
    write_doclang,
    write_page_xml,
)

etree = pytest.importorskip("lxml.etree")
SCHEMAS = Path(__file__).parent / "schemas"


def valid(xml: str, schema: str) -> None:
    xsd = etree.XMLSchema(etree.parse(str(SCHEMAS / schema)))
    if not xsd.validate(etree.fromstring(xml.encode("utf-8"))):
        raise AssertionError("\n".join(str(e) for e in xsd.error_log))


def _loc(*v):
    return "".join(f'<location value="{x}"/>' for x in v)


# Headers, a cell merged across two columns, one merged down two rows, text in a
# nested <text> and in <content>, and cells with locations of their own
DOC = f"""<doclang><table>{_loc(0, 0, 512, 256)}
  <corn/><ched/>Q1<ched/>Q2<nl/>
  <rhed/>North<fcel/><text>1,5</text><fcel/>2<nl/>
  <rhed/>South<fcel/>Merged across<lcel/><nl/>
  <fcel/>Down<fcel/><content>two  spaces</content><ecel/><nl/>
  <ucel/><ecel/><ecel/><nl/>
</table>
<text>{_loc(0, 300, 512, 400)}After the table.</text>
<table>{_loc(0, 410, 512, 500)}<fcel/>{_loc(0, 410, 256, 500)}A<fcel/>{_loc(256, 410, 512, 500)}B<nl/></table>
<table>{_loc(0, 501, 512, 511)}</table>
</doclang>"""

CSV = ',Q1,Q2\nNorth,"1,5",2\nSouth,Merged across,\nDown,two  spaces,\n,,'


@pytest.fixture
def page():
    return read_doclang(DOC)


class TestDocLang:
    def test_one_region_as_csv(self, page):
        assert page.labels == ["table", "text", "table", "table"]
        assert page.is_table == [True, False, True, True]
        assert page.is_text == [True, True, True, False]          # an empty table is a frame
        assert page.texts == [CSV, "After the table.", "A,B", ""]   # cell locations are not boxes

    def test_table_is_one_ssu(self, page):
        assert len(set(tag_ssus(page))) == 4
        one = "<table>{}<fcel/>x<nl/></table>"
        stacked = read_doclang(f"<doclang>{one.format(_loc(0, 0, 100, 50))}{one.format(_loc(0, 51, 100, 100))}</doclang>")
        assert len(set(tag_ssus(stacked))) == 2      # touching tables never merge
        assert mote(page.to_ground_truth(tag_ssus(page)), page.to_predictions()).mote == pytest.approx(0.0)

    def test_round_trip(self, page):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            xml = write_doclang(page)
        valid(xml, "doclang-0.11.xsd")
        again = read_doclang(xml)
        assert again.texts == page.texts and again.is_table == page.is_table


def _pts(x0, y0, x1, y1):
    return f'<Coords points="{x0},{y0} {x1},{y0} {x1},{y1} {x0},{y1}"/>'


def _cell(id, r, c, text, box, **role):
    extra = "".join(f' {k}="{v}"' for k, v in role.items())
    return (f'<TextRegion id="{id}">{_pts(*box)}<Roles><TableCellRole rowIndex="{r}" columnIndex="{c}"{extra}/>'
            f'</Roles><TextEquiv><Unicode>{text}</Unicode></TextEquiv></TextRegion>')


PAGE = f"""<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15">
  <Page imageWidth="200" imageHeight="200">
    <TableRegion id="t">{_pts(0, 0, 200, 100)}
      {_cell("c3", 1, 0, "Ann, B.", (0, 50, 200, 100), colSpan="2")}
      {_cell("c1", 0, 0, "Name", (0, 0, 100, 50), header="true")}{_cell("c2", 0, 1, "Age", (100, 0, 200, 50))}
    </TableRegion>
  </Page>
</PcGts>"""


class TestPage:
    def test_cells_laid_out_by_role(self):
        page = read_page_xml(PAGE)
        assert page.ids == ["t"] and page.labels == ["table"] and page.is_text == [True]
        assert page.is_table == [True] and page.texts == ['Name,Age\n"Ann, B.",']

    def test_transkribus_table_cells(self):
        xml = PAGE.split("<TableRegion")[0] + f"""
    <TableRegion id="t">{_pts(0, 0, 200, 100)}
      <TableCell id="a" row="0" col="1">{_pts(100, 0, 200, 100)}</TableCell>
      <TableCell id="b" row="0" col="0">{_pts(0, 0, 100, 100)}<TextLine id="l">{_pts(0, 0, 100, 100)}<TextEquiv><Unicode>x</Unicode></TextEquiv></TextLine></TableCell>
    </TableRegion></Page></PcGts>"""
        assert read_page_xml(xml).texts == ["x,"]

    def test_cells_without_roles_are_lines(self):
        page = read_page_xml(PAGE.replace("<Roles>", "<!--").replace("</Roles>", "-->"))
        assert page.texts == ["Ann, B.\nName\nAge"] and page.is_table == [True]

    def test_text_only_keeps_tables_of_text(self):
        assert read_page_xml(PAGE, text_only=True).ids == ["t"]


class TestWriters:
    def test_page_keeps_the_csv(self, page):
        xml = write_page_xml(page)
        valid(xml, "pagecontent-2019-07-15.xsd")
        assert "TableCellRole" not in xml
        again = read_page_xml(xml)
        assert again.texts == page.texts and again.is_table == page.is_table
        assert again.is_text == page.is_text

    def test_alto_one_line_per_row(self, page):
        with pytest.warns(UserWarning, match="ALTO has no tables: 2 tables"):
            xml = write_alto(page)
        valid(xml, "alto-4-4.xsd")
        again = read_alto(xml)
        assert again.texts[2] == "A,B" and again.texts[0].split("\n")[1] == 'North,"1,5",2'

    def test_dataframe(self, page):
        df = page.to_dataframe()
        assert df["is_table"].tolist() == [True, False, True, True]
        again = TextRegions.from_dataframe(df)
        assert again.is_table == page.is_table and again.texts == page.texts

    def test_any_class_mapped_to_table(self):
        df = pd.DataFrame({"x": [0], "y": [0], "width": [10], "height": [10], "class": ["Tab"],
                           "text": ["a,b\n1"]})
        xml = write_doclang(TextRegions.from_dataframe(df, image_size=(10, 10)), elements={"Tab": "table"})
        valid(xml, "doclang-0.11.xsd")
        again = read_doclang(xml)
        assert again.texts == ["a,b\n1,"] and again.labels == ["Tab"]   # short rows padded
