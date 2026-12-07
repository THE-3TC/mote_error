"""Write the METS file for the bundled Spiritualist page (p. 15).

The METS links ``ground_truth.xml`` (ALTO) and the page image. Its logical
structMap records the page's stories, grouped by hand from the page image
(2026-12-07): the whole page below the running head is one feature, "Facts
for Non-Spiritualists", whose intro says it is reprinted over this and the
next page, in five sections under smaller headings of one style. So it is
one ``ARTICLE`` holding five ``SECTION`` divs, each listing its blocks by
ALTO ID in reading order; sections run on across columns. The running head
(date, title, page number) is in no article. Read it with ``read_mets``
(the feature as one article) or ``read_mets(..., article_types="SECTION")``.

Run from the repository root:

    python scripts/make_spiritualist_mets.py
"""

import xml.etree.ElementTree as ET
from pathlib import Path

ASSET = Path(__file__).resolve().parents[1] / "src/mote_error/assets/spiritualist_p15"
ALTO_NS = "{http://www.loc.gov/standards/alto/ns-v4#}"
METS = "http://www.loc.gov/METS/"
XLINK = "http://www.w3.org/1999/xlink"

# (heading, first block, last block), from the page image. Blocks 1-3 are the
# running head. Columns: 1 = blocks 4-23, 2 = 24-38, 3 = 39-52, 4 = 53-61.
SECTIONS = [
    ("Facts for Non-Spiritualists", "block_4", "block_5"),               # the feature's intro
    ("Evidence that Spiritualism deserves investigation", "block_6", "block_44"),  # cols 1-3
    ("Mr. Home's affidavit", "block_45", "block_52"),
    ("What is the use of Spiritualism?", "block_53", "block_58"),
    ("How to form spirit circles", "block_59", "block_61"),              # runs on to p. 16
]


def main() -> None:
    alto = ET.parse(ASSET / "ground_truth.xml").getroot()
    blocks = [b.get("ID") for b in alto.iter(f"{ALTO_NS}TextBlock")]
    listed = [b for _, first, last in SECTIONS for b in blocks[blocks.index(first):blocks.index(last) + 1]]
    if listed != blocks[blocks.index(SECTIONS[0][1]):]:
        raise ValueError("the sections do not cover the blocks below the running head, in order")

    ET.register_namespace("mets", METS)
    ET.register_namespace("xlink", XLINK)
    ET.register_namespace("xsi", "http://www.w3.org/2001/XMLSchema-instance")
    m = lambda tag: f"{{{METS}}}{tag}"  # noqa: E731

    root = ET.Element(m("mets"), {
        "{http://www.w3.org/2001/XMLSchema-instance}schemaLocation":
            f"{METS} http://www.loc.gov/standards/mets/mets.xsd",
        "LABEL": "The Spiritualist, 3 December 1869, p. 15",
    })
    hdr = ET.SubElement(root, m("metsHdr"))
    agent = ET.SubElement(hdr, m("agent"), ROLE="CREATOR", TYPE="OTHER", OTHERTYPE="SOFTWARE")
    ET.SubElement(agent, m("name")).text = "mote_error scripts/make_spiritualist_mets.py"

    files = ET.SubElement(root, m("fileSec"))
    for use, fid, mime, href in [
        ("IMAGE", "IMG00001", "image/jpeg", "spiritualist_p15.jpg"),
        ("ALTO", "ALTO00001", "text/xml", "ground_truth.xml"),
    ]:
        grp = ET.SubElement(files, m("fileGrp"), USE=use)
        f = ET.SubElement(grp, m("file"), ID=fid, MIMETYPE=mime)
        ET.SubElement(f, m("FLocat"), {"LOCTYPE": "URL", f"{{{XLINK}}}href": href})

    phys = ET.SubElement(root, m("structMap"), TYPE="PHYSICAL")
    issue = ET.SubElement(phys, m("div"), TYPE="ISSUE", LABEL="No. 2, 3 December 1869")
    page = ET.SubElement(issue, m("div"), ID="PHYS_0001", TYPE="PAGE", ORDER="1", ORDERLABEL="15")
    ET.SubElement(page, m("fptr"), FILEID="IMG00001")
    ET.SubElement(page, m("fptr"), FILEID="ALTO00001")

    logical = ET.SubElement(root, m("structMap"), TYPE="LOGICAL")
    issue = ET.SubElement(logical, m("div"), ID="LOG_0000", TYPE="ISSUE")
    art = ET.SubElement(issue, m("div"), ID="LOG_0001", TYPE="ARTICLE", LABEL=SECTIONS[0][0])
    for k, (label, first, last) in enumerate(SECTIONS, 1):
        sec = ET.SubElement(art, m("div"), ID=f"LOG_0001_{k:02d}", TYPE="SECTION", LABEL=label)
        seq = ET.SubElement(ET.SubElement(sec, m("fptr")), m("seq"))
        for b in blocks[blocks.index(first):blocks.index(last) + 1]:
            ET.SubElement(seq, m("area"), FILEID="ALTO00001", BEGIN=b, BETYPE="IDREF")

    ET.indent(root)
    out = ASSET / "mets.xml"
    ET.ElementTree(root).write(out, encoding="UTF-8", xml_declaration=True)
    print(f"wrote {out}: 1 article, {len(SECTIONS)} sections, {len(listed)} blocks")


if __name__ == "__main__":
    main()
