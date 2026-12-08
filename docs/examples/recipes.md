# Recipes

Short pieces of code to copy, one task each. Every recipe runs as it is on
the page bundled with mote_error: `spiritualist_files()` gives its files'
paths. To use your own files, change the lines marked `# ← your file`.

The readers handle the common formats:

| Format | Example Sources | Read with |
|---|---|---|
| PAGE XML | Transkribus, eScriptorium, OCR-D, Larex | `read_page_xml` |
| ALTO XML | Transkribus, eScriptorium, Tesseract, ABBYY, library digitisation | `read_alto` |
| METS/ALTO | Library newspaper collections (with articles) | `read_mets` |
| DocLang | Docling, Granite Docling | `read_doclang` |

## Using the MOTe on predictions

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

### Score Docling or Granite Docling output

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

## Where the SSUs come from

MOTe works best when the ground truth's regions are grouped into SSUs (see
[Concepts](../concepts.md#where-ssus-come-from)). There are three ways to
get them, and the choice changes the score.

**1. From the file.** Files written by mote_error's writers store each
region's SSU, and the readers read them back. `to_ground_truth()` uses
them when they are there. The bundled ground truth has them:

```python
regions = read_alto(files["ground_truth.xml"])                      # ← your file
print(regions.ssu_ids[:5])
stored = regions.to_ground_truth()
```

```text
['ssu1.page_header', 'ssu2.page_header', 'ssu3.page_header', 'ssu4.heading', 'ssu5.text']
```

**2. Inferred with `tag_ssus`.** Most files record no SSUs, but PAGE, ALTO
and DocLang files usually record each region's class (heading, paragraph,
...), and that is enough. `tag_ssus` joins a region to the one before it in
reading order when both have the same class and it sits directly below;
otherwise it starts a new SSU. It never joins across the file's own groups:
PAGE reading-order groups, METS articles or DocLang groups. Granite's
DocLang output has classes but no SSUs:

```python
from mote_error import tag_ssus

granite = read_doclang(files["granite_docling.dclg"], image_size=(2479, 3508))  # ← your file
ssus = tag_ssus(granite)
print(len(granite), "regions in", len(set(ssus)), "SSUs")
inferred = granite.to_ground_truth(ssus)
```

```text
65 regions in 13 SSUs
```

The ids are plain strings, so you can check or correct them before
scoring. If a file records no classes, `tag_ssus` stops with an error
rather than guess them.

**3. None: each region its own SSU.** `to_ground_truth("per_region")`
groups nothing. Then any predicted box that spans two regions counts as
Trespass, even two paragraphs of one article.

The same Tesseract output, scored against the same ground truth with each
choice:

```python
tesseract = read_alto(files["tesseract.xml"]).to_predictions()
print("stored SSUs:  ", mote(stored, tesseract))
print("tag_ssus:     ", mote(regions.to_ground_truth(tag_ssus(regions)), tesseract))
print("one per region", mote(regions.to_ground_truth("per_region"), tesseract))
```

```text
stored SSUs:   MOTe=0.060  (Missing=0.051  Overlap=0.007  Trespass=0.002)  Excess=0.006
tag_ssus:      MOTe=0.060  (Missing=0.051  Overlap=0.007  Trespass=0.002)  Excess=0.006
one per region MOTe=0.097  (Missing=0.051  Overlap=0.007  Trespass=0.039)  Excess=0.006
```

The stored SSUs and `tag_ssus` agree, as the stored ones were made by
`tag_ssus`. With one SSU per region, Trespass is nearly twenty times as
high: Tesseract's paragraphs often span two of the ground truth's blocks,
which is not an error. Missing and Overlap do not depend on the SSUs.

## Calculate the Character Error Vector (CEV)

For the full breakdown, the CEV needs the ground-truth characters'
positions and the OCR of the ground-truth regions. Without either, it still
gives a bag-of-characters score for the whole page, `d_total`, from the
ground-truth text and the text your pipeline produced:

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
[Comparing models](comparing-models.md#text-the-cev).

## Check a digitisation run without ground truth

Most pages of a large digitisation programme have no ground truth.
`page_coverage` still says how much of each page the parse covers, and how
much overlap there is:

```python
from mote_error import load_spiritualist_example, page_coverage

example = load_spiritualist_example()
parses = {
    "Granite Docling": example.predictions["granite_docling"].to_predictions(),
    "Tesseract": example.predictions["tesseract"].to_predictions(),
    "Synthetic": example.synthetic,
}
for name, preds in parses.items():
    print(name, page_coverage(preds, image_size=example.regions.image_size))
```

```text
Granite Docling Coverage=0.722  Overlap=0.001
Tesseract Coverage=0.703  Overlap=0.005
Synthetic Coverage=0.754  Overlap=0.054
```

Coverage never reaches 1, as margins and gutters hold no text, so compare
it between pages of the same kind rather than read it on its own. Here
the flawed synthetic parse even covers the most, because it has boxes in
the margins. Overlap is the clearer warning: a good parse has almost none.

Over a whole run, score every page and look at the ones that stand out.
From the [command line](../command-line.md):

```sh
mote-error coverage alto_folder --out coverage.csv
```

or in Python:

```py
from pathlib import Path
import pandas as pd
from mote_error import page_coverage, read_alto

rows = []
for path in sorted(Path("alto").glob("*.xml")):                     # ← your folder
    regions = read_alto(path)
    rows.append({"page": path.stem, **page_coverage(regions.to_predictions(), regions.image_size).as_dict()})
scores = pd.DataFrame(rows)

low = scores.coverage < scores.coverage.median() - 0.15             # much less covered than usual
print(scores[low | (scores.overlap > 0.01)])
```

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

## Save your results as PAGE, ALTO or DocLang

OCR and layout results often end up in a pandas DataFrame, one row per
region. `TextRegions.pages_from_dataframe` turns it into pages, which the
writers save in the standard formats for others to use:

```python
from pathlib import Path

from mote_error import TextRegions, read_doclang, write_alto, write_doclang, write_page_xml

# A stand-in for your results: the bundled page as a DataFrame, one row per region
df = read_alto(files["ground_truth.xml"]).to_dataframe(filename="spiritualist_p15.jpg")  # ← your frame

pages = TextRegions.pages_from_dataframe(df)
Path("page").mkdir(exist_ok=True)
Path("alto").mkdir(exist_ok=True)
for name, page in pages.items():                                    # name: the image's file name
    write_page_xml(page, f"page/{Path(name).stem}.xml", image_filename=name)
    write_alto(page, f"alto/{Path(name).stem}.xml", image_filename=name)
write_doclang(list(pages.values()), "results.dclx", elements={"list": "text"})   # all pages in one archive

print(sorted(set(read_doclang("results.dclx").labels)))
```

```text
['heading', 'list', 'page_header', 'text']
```

The frame needs each region's box (`x`, `y`, `width`, `height`, or
`polygon_points`) and the page size (`image_width`, `image_height`); the
other columns, such as `text`, `class` and `ssu_id`, are optional. See
[`TextRegions.from_dataframe`](../reference/inputs.md) for the full list.

Class names are never guessed, so two things are yours to state:

- **Which regions are not text.** Images, figures and other non-text
  regions are part of the layout. Give the frame an `is_text` column, or
  name their classes: `pages_from_dataframe(df, non_text_classes={"Photo",
  "Diagram"})`. Without either, every region is text.
- **What your classes are in DocLang.** DocLang has its own element
  names, so `write_doclang` takes `elements={your class: DocLang
  element}`. The elements are `text`, `heading`, `page_header`,
  `page_footer`, `footnote`, `formula`, `code`, `picture`, `chart` and
  `table`. A class that is already one of these needs no mapping, as with
  `heading`, `page_header` and `text` above; `list` is not, so it is
  mapped to `text`. Any class left unmapped is written as `<text>` (or
  `<picture>` if it is not text), with a warning naming it. Your class is
  kept as the element's `<label>`, so reading the file back gives your
  classes, not DocLang's: `list` above comes back as `list`.

PAGE and ALTO take any class names. PAGE escapes characters its
attributes reserve, so any name reads back unchanged.

The writers are a convenience for sharing results, not full converters:
DocLang keeps boxes only, ALTO lines carry no positions of their own, and
tables are saved as their text. For more, use the format's own tools.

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
the scores as a spreadsheet. The [command line](../command-line.md) does
this for any mix of PAGE, ALTO, METS, DocLang and CSV files:

```sh
mote-error mote ground_truth predictions --ssus infer --out mote_scores.csv
```

In Python, for more control:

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
