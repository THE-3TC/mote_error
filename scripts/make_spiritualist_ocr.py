"""Run Tesseract on the bundled Spiritualist page's regions (p. 15).

Writes two assets, both from the full-resolution colour scan (2479 x 3508),
which is not bundled; pass its path:

- ``tesseract_on_gt.json``: OCR of the ground-truth regions, ``{SSU label:
  text}``. Each SSU is read as one image: the box around its blocks, with
  everything outside its blocks painted white. (Cropping blocks one by one
  reads their boundary lines twice, as their boxes overlap a little; the
  plain box around an SSU takes in slivers of the next column.)
- ``tesseract_on_synthetic.json``: OCR of each box of ``synthetic_boxes.csv``,
  a list in the CSV's order.

Each crop is exactly its box, given a 12-pixel white border (Tesseract
misreads text that touches the image's edge).

Tesseract 5.3.4, ``-l eng --psm 6`` (one uniform block of text), default
settings otherwise.

    python scripts/make_spiritualist_ocr.py /path/to/0015_p015.jpg
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps

from mote_error import read_alto

ASSET = Path(__file__).resolve().parents[1] / "src/mote_error/assets/spiritualist_p15"


BORDER = 12  # white pixels added around each crop: Tesseract misreads text that touches the edge


def ocr(image: Image.Image, box) -> str:
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    with tempfile.TemporaryDirectory() as tmp:
        crop = Path(tmp) / "crop.png"
        ImageOps.expand(image.crop((x0, y0, x1, y1)), border=BORDER, fill="white").save(crop)
        out = subprocess.run(["tesseract", str(crop), "stdout", "-l", "eng", "--psm", "6"],
                             capture_output=True, text=True, check=True).stdout
    return "\n".join(line for line in out.splitlines() if line.strip())


def main(scan: str) -> None:
    image = Image.open(scan).convert("RGB")
    if image.size != (2479, 3508):
        raise ValueError(f"expected the 2479 x 3508 scan, got {image.size}")
    gt = read_alto(ASSET / "ground_truth.xml")  # the scan's pixels
    boxes_of: dict = {}
    for ssu, poly in zip(gt.ssu_ids, gt.polygons):
        boxes_of.setdefault(ssu, []).append(poly)
    on_gt = {}
    for ssu, polys in boxes_of.items():
        # Only the SSU's own blocks: everything else on the page painted white
        mask = Image.new("L", image.size, 0)
        draw = ImageDraw.Draw(mask)
        for poly in polys:
            draw.polygon([tuple(p) for p in poly], fill=255)
        own = Image.composite(image, Image.new("RGB", image.size, "white"), mask)
        pts = np.vstack(polys)
        on_gt[ssu] = ocr(own, (*pts.min(axis=0), *pts.max(axis=0)))
    boxes = pd.read_csv(ASSET / "synthetic_boxes.csv")
    on_synthetic = [ocr(image, row) for row in boxes[["x0", "y0", "x1", "y1"]].itertuples(index=False)]
    for name, data in [("tesseract_on_gt.json", on_gt), ("tesseract_on_synthetic.json", on_synthetic)]:
        (ASSET / name).write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
        print(f"wrote {ASSET / name}")


if __name__ == "__main__":
    main(sys.argv[1])
