# Recipes

Short pieces of code to copy, one task each. Every recipe runs as it is on
the page bundled with mote_error: `spiritualist_files()` gives its files'
paths. To use your own files, change the lines marked `# ← your file`.

The readers handle the common formats:

| Format | Usually from | Read with |
|---|---|---|
| PAGE XML | Transkribus, eScriptorium, OCR-D, Larex | `read_page_xml` |
| ALTO XML | Transkribus, eScriptorium, Tesseract, ABBYY, library digitisation | `read_alto` |
| METS/ALTO | Library newspaper collections (with articles) | `read_mets` |
| DocLang | Docling, Granite Docling | `read_doclang` |

## Score a model's output against your ground truth

The ground truth and the model's output can be in any of the formats
above. Here both are ALTO: hand-corrected ground truth, and Tesseract's
output.

```python
from mote_error import mote, read_alto, spiritualist_files

files = spiritualist_files()
gt = read_alto(files["ground_truth.xml"]).to_ground_truth()        # ← your file
preds = read_alto(files["tesseract.xml"]).to_predictions()         # ← your file
print(mote(gt, preds))
```

```text
MOTe=0.060  (Missing=0.051  Overlap=0.007  Trespass=0.002)  Excess=0.006
```

For PAGE XML, use `read_page_xml` in the same way.

## Score Docling or Granite Docling output

DocLang records positions on a grid rather than in pixels, so give it the
page image's size in pixels, `(width, height)`:

```python
from mote_error import read_doclang

granite = read_doclang(files["granite_docling.dclg"], image_size=(2479, 3508))  # ← your file and image size
print(mote(gt, granite.to_predictions()))
```

```text
MOTe=0.034  (Missing=0.031  Overlap=0.002  Trespass=0.002)  Excess=0.017
```

## Read a newspaper's METS/ALTO, with its articles

METS lists which regions make up each article. `read_mets` reads the page
through its ALTO and keeps the articles, so a region that crosses from one
article into another counts as Trespass:

```python
from mote_error import read_mets

page = read_mets(files["mets.xml"])                                 # ← your file
print(len(page), "regions in", len(page.reading_order), "article")
gt = page.to_ground_truth()
```

```text
61 regions in 1 article
```

A file with several pages needs `page=` (counting from 0), or use
`read_mets_pages` to read them all. If your METS marks articles with a
different `TYPE` than `ARTICLE`, say so with `article_types=`; this one
also divides its article into sections:

```python
sections = read_mets(files["mets.xml"], article_types="SECTION")
print(len(sections.reading_order), "sections")
```

```text
5 sections
```

## Ground truth without SSUs

MOTe needs the ground truth's regions grouped into SSUs (see
[Concepts](../concepts.md#ssus)). Where a file records its regions' classes
(heading, paragraph, ...) but no grouping, `tag_ssus` infers one: it joins a
region to the one before it when both have the same class and it sits
directly below.

```python
from mote_error import tag_ssus

regions = read_doclang(files["granite_docling.dclg"], image_size=(2479, 3508))  # ← your file
ssus = tag_ssus(regions)
gt = regions.to_ground_truth(ssus)
print(len(regions), "regions in", len(set(ssus)), "SSUs")
```

```text
65 regions in 13 SSUs
```

If the file records no classes either, `tag_ssus` stops with an error
rather than guess: pass your own grouping to `to_ground_truth`, or
`to_ground_truth("per_region")` to make each region its own SSU.

## Score the text

The CEV needs the ground-truth text and the text your pipeline produced:

```python
from mote_error import cev

gt_text = read_alto(files["ground_truth.xml"]).text                 # ← your file
ocr = read_alto(files["tesseract.xml"]).texts                       # ← your file
print(cev(gt_text, ocr))
```

```text
SpACER  d_total=0.016
```

To separate the OCR's error from the layout's, see
[One page, three parses](one-page-three-parses.md#text-the-cev).

## Convert between formats

Read one format and write another. Positioned words and lines are kept when
you pass them:

```python
from mote_error import read_page_xml, write_alto, write_page_xml

regions = read_alto(files["ground_truth.xml"])                      # ← your file
words = read_alto(files["ground_truth.xml"], level="word")
write_page_xml(regions, "page15.page.xml", words=words, image_filename="spiritualist_p15.jpg")

granite = read_doclang(files["granite_docling.dclg"], image_size=(2479, 3508))
write_alto(granite, "page15.granite.alto.xml", image_filename="spiritualist_p15.jpg")

print(len(read_page_xml("page15.page.xml")), "regions written as PAGE")
```

```text
61 regions written as PAGE
```

The writers keep each region's class, its SSU and the reading order, and
`write_doclang` writes DocLang.

## Score YOLO output

With [Ultralytics](https://docs.ultralytics.com) (YOLO, RT-DETR,
DocLayout-YOLO) installed, pass one page's result:

```py
from ultralytics import YOLO
from mote_error import Predictions

model = YOLO("your_model.pt")                                       # ← your model
result = model.predict("page.jpg")[0]                               # ← your page
preds = Predictions.from_ultralytics(result)
print(mote(gt, preds))
```

Labels saved by YOLO (`save_txt=True`) read with
`Predictions.from_yolo_txt(path, image_size=(width, height))`.

## Score a folder of pages

Pair ground truth and predictions by file name, score each page, and save
the scores as a spreadsheet:

```py
from pathlib import Path
import pandas as pd
from mote_error import mote, read_alto, read_page_xml

gt_folder = Path("ground_truth")                                    # ← your folder
pred_folder = Path("predictions")                                   # ← your folder

rows = []
for gt_file in sorted(gt_folder.glob("*.xml")):
    gt = read_page_xml(gt_file).to_ground_truth()
    preds = read_alto(pred_folder / gt_file.name).to_predictions()
    rows.append({"page": gt_file.stem, **mote(gt, preds).as_dict()})

scores = pd.DataFrame(rows)
scores.to_csv("mote_scores.csv", index=False)
print(scores.describe())
```

Report the mean (or median) of the pages' scores: each page counts once,
whatever its size.
