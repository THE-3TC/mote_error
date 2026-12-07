<p align="center">
  <img src="https://raw.githubusercontent.com/THE-3TC/mote_error/main/docs/mote_error_banner.svg"
       alt="mote_error" width="700">
</p>


**Decomposable evaluation metrics for document understanding pipelines — the MOTe error for layout parsing, and the Character Error Vector for page-level OCR**

[![PyPI version](https://img.shields.io/pypi/v/mote_error)](https://pypi.org/project/mote_error/)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

> **mote_error is the successor to [`cotescore`](https://pypi.org/project/cotescore/).** The layout metric has been reframed from the COTe score into the MOTe error; see [Coming from the COTe score?](#layout-parsing--the-mote-error) below.


## Overview

Document Layout Analysis (DLA) is the process of parsing a page into meaningful elements, typically using machine learning models. Traditional evaluation metrics such as IoU, F1, and mAP were designed for 3D-to-2D image projections (e.g. photographs) and can give misleading results for natively 2D printed documents.

Document understanding pipelines generally have two stages. The first stage parses the page into individual visual elements or regions, effectively focusing on answering **where is the text?**. The second stage is the Optical Character Recognition, where the text is transcribed in to machine readable format, answering **what does the text say?**. When the output text quality is poor conventional metrics can struggle to identify the root cause. 

The **mote_error** library provides decomposable metrics for both the parsing and OCR stages of the pipeline.  

A brief overview of the keys ideas is shown in the table below

| Measure | Question | Unit | OCR? |
|---|---|---|---|
| MOTe | How well does the layout match the ground truth? | area | no |
| CEV (SpACER, CDD) | Page level character errors score accounting for both parsing and OCR | anonymous character counts | measured |
| CPE | MOTe for character errors, how many character errors does the layout cause, and of which kind? | identified characters | assumed perfect |
| CER | How wrong is the final text, in order? | character sequence | measured |

For a conceptual introduction to these metrics there is a blog post on the [MOTe error](https://the-3tc.github.io/blog/mote-error/), a blog post on the [CEV](https://the-3tc.github.io/blog/cev-score/), and two [tutorials](https://lightning.ai/the3tc/templates/cotescore-library-tutorial) available to run for free on a lightning ai studio (written for `cotescore`).



### Layout parsing — the MOTe error


- **Structural Semantic Units (SSUs)** — a relational labelling approach that shifts focus from the physical bounding boxes of regions to the semantic structure of the content.
- **MOTe error** — a decomposable error that breaks page-parsing quality into interpretable components:
  - **M**issing — ground-truth area that no prediction covers (the complement of Coverage)
  - **O**verlap — redundant predictions covering the same ground-truth area
  - **T**respass — predictions that cross semantic boundaries into a different SSU
  - **e**xcess — a support metric for predictions that fall on background or white-space

$$\mathrm{MOTe} = \mathcal{M} + \mathcal{O} + \mathcal{T}$$

0 is a perfectly parsed page and 1 is a page with no predictions. Values above 1 are possible, and mean that Overlap plus Trespass outweigh the area the predictions cover. Excess is reported alongside but is not part of the sum.

MOTe is more informative than traditional metrics, reveals distinct model failure modes, and remains useful even when explicit SSU labels are unavailable. Because it works on per-instance masks it also applies to instance and panoptic segmentation (where Overlap is zero by construction).

> **Coming from the COTe score?** MOTe is the same decomposition reframed as an error. With default weights `MOTe = 1 − COTe` and `Missing = 1 − Coverage`, so previously computed results convert directly.

### Page-level OCR — the Character Error Vector

Character Error Rate assumes the text was parsed perfectly. When it was not, the reading order is wrong, the alignment CER depends on becomes meaningless, and the metric breaks down precisely when a diagnosis is most needed.

- **Character Error Vector (CEV)** — a bag-of-characters evaluator that needs no alignment, and decomposes page-level OCR error into **parsing**, **OCR** and **interaction** components.
- **Two instantiations** ship with the library: **SpACER** (Spatially Aware Character Error Rate), a count-based metric analogous to CER, and **CDD**, a character-distribution distance built on the Jensen–Shannon distance.

Because the components separate the stages, the CEV can say whether the transcription was let down by the parser or by the OCR engine. This library is the reference implementation for the CEV paper.

## Installation

```bash
pip install mote_error
```

That is all you need to compute MOTe and CEV scores on predictions you already have. Running the layout models themselves requires extra dependencies — see [Optional extras](#optional-extras--running-the-benchmark-models) at the end.

## Quick Start

The library ships with a bundled limerick case study that you can use to try it out immediately.

```python
from mote_error import mote, GroundTruth, Predictions, load_limerick_example

# The bundled example: a character table, the page image, and example predicted boxes
chars, image, pred_boxes = load_limerick_example()
h, w = image.shape[:2]

gt = GroundTruth.from_char_table(chars, image_size=(w, h))
preds = Predictions.from_boxes(
    [[b["x"], b["y"], b["width"], b["height"]] for b in pred_boxes], fmt="xywh"
)

result = mote(gt, preds)
print(result)        # MOTe=0.330  (Missing=0.087  Overlap=0.122  Trespass=0.122)  Excess=0.073
result.plot(image)   # the pixel-state figure below
```

---

![MOTe pixel-state visualisation showing Covered, Missing, Overlap, Trespass and Excess regions](docs/example_mote_components.png)

*MOTe pixel-state visualisation: each pixel in the document is classified as Covered (green), Overlap (yellow), Trespass (red), Trespass AND Overlap (purple), Missing (grey), or Excess (blue). Produced by `notebooks/limerick_analysis.py`.*

---

See [`notebooks/limerick_analysis.py`](notebooks/limerick_analysis.py) for a full worked example comparing MOTe against F1 and mean IoU at different granularity levels.

## Which metric?

The three metrics are separate, and which ones you can use depends on the ground truth you have:

| Your ground truth | Layout | OCR pipeline |
|---|---|---|
| Regions only (the usual case) | `mote(gt, preds)` | `cev(gt_text, ocr, ocr_on_gt=...)`: `d_ocr` and `d_total` |
| Character positions as well | `cpe(gt_chars, preds)` | `cev(gt_chars, ocr, preds=...)`: all four components |

Each takes one page. Results have `.as_dict()`, so a dataset is `pd.DataFrame([mote(g, p).as_dict() for g, p in pages])`.

## Bringing your own data

Each format has a named converter. Nothing is auto-detected, because an `(N, 4)` array alone cannot say whether it is `xywh`, `xyxy` or `cxcywh`, or whether it is in pixels or normalised. If you pass a metric something unconverted, the error names the converter to use.

| Your data | Converter |
|---|---|
| Ultralytics / YOLO / DocLayout-YOLO `Results` | `Predictions.from_ultralytics(model.predict(img)[0])` |
| YOLO label file (`save_txt=True`) | `Predictions.from_yolo_txt(path, image_size=(w, h), class_names=...)` |
| COCO results list or dataset JSON | `Predictions.from_coco(coco, image_id=...)` / `GroundTruth.from_coco(coco, image_id=..., ssu_key=...)` |
| HuggingFace object detection | `Predictions.from_hf_detection(result, id2label=model.config.id2label)` |
| HuggingFace instance / panoptic segmentation | `Predictions.from_hf_instance_seg(result)` / `Predictions.from_hf_panoptic_seg(result)` |
| Any box array | `Predictions.from_boxes(arr, fmt="xyxy")` / `GroundTruth.from_boxes(arr, fmt=..., image_size=..., ssu_ids=...)` |
| Masks or polygons | `Predictions.from_masks(masks)`, `Predictions.from_polygons(polys)`, `GroundTruth.from_polygons(...)` |
| An SSU id map | `GroundTruth.from_ssu_map(ssu_map)` |
| A character table (the bundled datasets) | `GroundTruth.from_char_table(...)` for regions, `GroundTruthChars.from_char_table(...)` for characters |
| Character positions as arrays | `GroundTruthChars.from_positions(chars, xs, ys, ssu_ids, image_size=(w, h))` |
| PAGE XML (Transkribus, OCR-D, eScriptorium) | `read_page_xml(path)`, then `.to_predictions()`, `.to_ground_truth(...)`, `.texts` |
| ALTO XML (Tesseract, ABBYY, Kraken) | `read_alto(path)`, with the same methods |
| Word boxes, no character positions (ALTO or PAGE at `level="word"`, or a DataFrame) | `words_to_chars(words, regions)`, then `GroundTruthChars.from_char_table(...)` |

```python
from ultralytics import YOLO
from mote_error import mote, GroundTruth, Predictions

model = YOLO("yolov8n.pt")   # or any layout model with the Ultralytics API
gt = GroundTruth.from_coco("annotations.json", image_id=3, ssu_key="ssu_id")
preds = Predictions.from_ultralytics(model.predict("page_3.png")[0])
print(mote(gt, preds))
```

### PAGE, ALTO, METS and DocLang files

PAGE and ALTO hold regions and their text together, so one file serves every metric:

```python
from mote_error import read_alto, read_page_xml, tag_ssus, mote, cev

ocr = read_alto("ocr/page_0001.xml")                  # a pipeline's output
gt = read_page_xml("gt/page_0001.xml")                # ground truth

preds = ocr.to_predictions()
print(mote(gt.to_ground_truth(tag_ssus(gt)), preds))
print(cev(gt.texts, ocr.texts, preds=preds))
```

- **Non-text regions are part of the layout**, so they are read by default: PAGE image, graphic, chart, table, maths and other regions, ALTO `Illustration`, and DocLang `picture`. Their class is the region kind (`image`, `illustration`, `picture`, ...) and their text is empty; `page.is_text` tells them apart. Separators and noise are not read, as they are not content; that includes ALTO `GraphicalElement`, which ALTO defines as a separator (Tesseract writes its column rules as them). A region holding other regions gives way to them, except a table (below). Pass `text_only=True` for text regions alone, as the HNLA2013 experiments used.
- **A table is one region and one SSU**, not a collection of cells. Its box is the table's and its text is the table as CSV, a merged cell's text in its first position, so CEV and CPE compare the cell text; `page.is_table` marks tables, which are never joined to neighbouring SSUs. Cell positions come from PAGE `TableCellRole`s (or Transkribus `TableCell`s) and from DocLang's OTSL tokens, and are used only to lay out the CSV; a PAGE table whose cells give no position has its cells' texts one per line. A table with no text is an empty frame, which is non-text. mote_error evaluates tables rather than converting them: for table structure, use the format's own tools.
- `level` sets what counts as one region: `"region"` (PAGE `TextRegion`, ALTO `TextBlock`; the default), `"line"` or `"word"`.
- Each region's text comes from the finest level that has text, so words win over a line's own text. With several PAGE readings, the highest `conf` wins, then `index="1"`; pass `reading=2` for a specific index.
- Regions keep their polygons. ALTO elements use their `<Shape><Polygon>` when present (written for curved and warped lines), otherwise their rectangle.
- **ALTO units.** Files in pixels need nothing extra. Files in `mm10` or `inch1200` need `image_size=(width, height)`, the scan's size in pixels; the scale comes from the `<Page>` dimensions, or from `dpi=` if the file has none.
- **ALTO without blocks.** Some tools (pdfalto, as in the National Library of Scotland's newspaper data) write `TextLine`s straight into the page with no `TextBlock`s. Such a file has no regions, so reading it at `level="region"` raises an error; read it with `level="line"`.
- **Multi-page ALTO.** A file holding several `<Page>`s (as Tesseract writes for a multi-page TIFF or PDF) raises an error rather than silently reading one: pass `page=i` (from 0), or use `read_alto_pages(path)` for a list with one entry per page.
- **METS.** Digitised newspapers often come as a METS file linking one ALTO file per page, with a logical structMap that lists each article's blocks. `read_mets(path, page=i)` (or `read_mets_pages(path)`) reads a page as `read_alto` does, and fills in each article as a reading-order group and each block's METS `div TYPE` (`HEADING`, `PARAGRAPH`, ...) as its class. An article is not one SSU: `tag_ssus` still splits it at changes of class, column breaks and gaps, but never joins two articles. Pass `article_types=` when your file marks articles with another `TYPE`; the error lists the ones it has. The ALTO files are those of the `fileGrp`s whose `USE` names ALTO, since a METS file may link other XML transcriptions too; failing that, `USE` `TEXT`, `FULLTEXT` or `OCR`, or any XML file.
- **DocLang.** `read_doclang(path, page=i)` (or `read_doclang_pages`) reads `.dclg` files and `.dclx` archives. Every element with a `<location>` box is a region, classed by its element name (`heading`, `text`, `caption`, `table`, `page_footer`, ...); tables are one region, and pictures are skipped but their captions kept. DocLang coordinates sit on a grid (512 by 512 by default), so they are scaled to `image_size`, else the archive's page image, else the head's `<page_size>`, else the grid itself. Reading order is document order. `thread_id`s (a paragraph continued in the next column or page) are kept in `page.attribute("thread_id")` but do not join SSUs.

**SSUs from the file.** `tag_ssus(page)` infers one SSU id per region when the file does not state them. Two regions share an SSU when they have the same class, are consecutive in reading order, and the second sits directly below the first (overlapping it horizontally, with a vertical gap of at most `max_gap`, 1% of the page height by default). A change of class, a column break or a gap starts a new SSU. A non-text region (an image, a graphic) is always its own SSU. Two articles with no heading between them, whose paragraphs touch, become one SSU, since nothing in the file separates them. In PAGE, each group of the `<ReadingOrder>` is one such sequence: an `OrderedGroup` in its index order, and an `UnorderedGroup` (Europeana Newspapers ground truth puts each advert's lines in one) in the order the file lists its regions; no SSU crosses a group, and regions in no group, such as page numbers, are each their own SSU. The result is a plain list, so you can check or correct it before `to_ground_truth`.

Classes are only ever the ones the file states: the PAGE `type` of each `TextRegion`, or for ALTO the `LABEL` of the tag an element's `TAGREFS` points to. Only whether two classes are equal matters, so any vocabulary works. A file without classes raises an error rather than having them guessed.

SSU ids already in a file are read into `page.ssu_ids` when they use the conventions the writers use (PAGE `<Labels><Label type="ssu" value="3"/></Labels>`, ALTO tags with `TYPE="ssu"`), and `to_ground_truth()` uses them by default. Others can be read by hand: `page.custom("structure", "id")` for PAGE `custom` attributes, or `page.attribute("SSU")` for any XML attribute. Any labels work as `ssu_ids`; regions sharing a label share an SSU.

**Ground truth needs SSU ids.** An SSU groups the regions whose text belongs together, such as a headline and its article. If your annotations have no SSU field, each region is treated as its own SSU and you get a warning. MOTe still works, but a prediction spanning two regions that belong together counts as Trespass. Pass `ssu_ids="per_region"` to make that choice explicit and silence the warning.

Predictions made at a different resolution from the ground truth are rescaled automatically, as long as the converter knows their image size. The Ultralytics, YOLO, COCO and mask converters record it; for `from_boxes`, pass `image_size` when it differs from the ground truth.

### DataFrames, and writing PAGE, ALTO and DocLang

Results often end up in a pandas DataFrame, one row per region. `TextRegions.from_dataframe(df)` reads one page from it and `TextRegions.pages_from_dataframe(df)` reads every page, as `{filename: TextRegions}`. `page.to_dataframe()` goes the other way, for any page from any reader. The standard columns are `filename`, `image_width`, `image_height`, `id`, `x`, `y`, `width`, `height` or `polygon_points` (`"x,y x,y ..."`), `text`, `class`, `ssu_id`, `is_text`, `is_table` and `confidence`. Only the geometry and the image size are required; other names map in with `columns=`. Every region is text unless an `is_text` column says otherwise or you name the non-text classes with `non_text_classes={"Photo", "Diagram"}`; class names are never guessed:

```python
from mote_error import TextRegions, write_page_xml, write_alto

pages = TextRegions.pages_from_dataframe(df, columns={"text": "gt_text"})
for name, page in pages.items():
    write_page_xml(page, f"page/{Path(name).stem}.xml", image_filename=name)
    write_alto(page, f"alto/{Path(name).stem}.xml", image_filename=name)

write_doclang(list(pages.values()), "collection.dclx")   # all pages in one DocLang archive
```

`write_page_xml` (PAGE 2019), `write_alto` (ALTO 4.4) and `write_doclang` (DocLang 0.11, a `.dclg` file or a `.dclx` archive) write files that validate against the official schemas and read back to the same regions, texts, classes and SSUs. Any reader's output can be written, so they also convert between formats. Neither format has a field for SSUs, so they are written as the readers expect them: PAGE's own semantic labels (`<Labels><Label type="ssu" value="X"/></Labels>` on each region), ALTO `StructureTag`s with `TYPE="ssu"` referenced from `TAGREFS`, and DocLang `<custom><mote:ssu value="X"/></custom>` in mote_error's own namespace. A file read with SSUs keeps them in `page.ssu_ids`, which `to_ground_truth()` uses by default.

Tables are written as their CSV text, not their cells: the writers are a convenience for saving results, and the format's own tools (Docling for DocLang, Transkribus or OCR-D for PAGE) handle full table structure. PAGE gets a `TableRegion` holding one `TextRegion` with the CSV, DocLang a plain `<table>` grid of `<fcel/>` cells, and ALTO, which has no tables, a `TextBlock` with one `TextLine` per row (with a warning). Any class mapped to `table` in DocLang is written this way.

Classes outside PAGE's fixed list of `TextRegion` types are written as `type="other"` with the class in `custom`; any characters the `custom` syntax reserves (`{ } ; :` and `\`) are escaped as `\uXXXX`, as Transkribus does, and decoded on reading, so any class name round-trips. ALTO has no reading order beyond block order, so blocks are written in reading order. ALTO keeps text in `TextLine`s, but a region holds no line positions, so the writer gives its lines none rather than making them up. A newline in OCR text need not be a line on the page (most modern OCR is not diplomatic), so by default each block's text is one `TextLine` and newlines read back as spaces; pass `diplomatic_lines=True` when your newlines are the page's lines. PAGE keeps the text whole, newlines included, in each region's `TextEquiv`. DocLang has no lines either; a text whose newlines or repeated spaces DocLang would collapse is written in `<content>`, which keeps it exactly.

**Word-level ground truth.** `write_alto(regions, path, words=words)` writes the text blocks from positioned words instead of their text: one `TextLine` per line, its box the union of its words', and one `String` per word with its box. Each word names its block and line in `words.region_index` and `words.line_index`. Files read at `level="word"` (ALTO or PAGE) have them already, so `write_alto(read_alto(f), out, words=read_alto(f, level="word"))` round-trips; from a DataFrame, give `region_index` (a position in `regions`) and `line_index` columns. Blocks keep their own box, class and SSU.

**Characters from words.** CPE and the spatial CEV need each character's position, which word-level files do not record. `words_to_chars(words, regions)` infers them as its own, visible step: it shares each word's box among its characters in proportion to Times-Roman advance widths (a full stop narrow, an `m` wide; `widths="uniform"` splits evenly), and gives each word its block's SSU and class. On rendered pages with true character boxes, in five fonts none of them Times, this put 97% of character centres inside the true box, against 89% for an even split.

```python
from mote_error import read_alto, words_to_chars, GroundTruthChars
regions, words = read_alto("gt.xml"), read_alto("gt.xml", level="word")
gt_chars = GroundTruthChars.from_char_table(words_to_chars(words, regions), image_size=regions.image_size)
```

DocLang has its own element vocabulary, so `write_doclang` needs your classes mapped to it; names are never guessed:

```python
write_doclang(page, "page.dclg", elements={"Title": "heading", "Running head": "page_header",
                                           "plain text": "text", "Photo": "picture", "Diagram": "chart"})
```

Targets are `text`, `heading`, `page_header`, `page_footer`, `footnote`, `formula`, `code`, `picture`, `chart` and `table`. A class that already is a DocLang element name needs no mapping. Any other class is written as `<text>` (or `<picture>`, if not text) with a warning naming it; map it to `text` to keep it as text deliberately. The class itself is always kept as the element's `<label>`, so reading the file back gives your classes, not DocLang's. Coordinates are whole pixels, and polygons become their bounding boxes, as DocLang has boxes only. Regions are written in reading order, with each reading-order group (METS articles, say) in a `<group>`.

## The MOTe error

`mote(gt, preds)` returns a `MOTeResult`: read `.mote`, `.missing`, `.overlap`, `.trespass` and `.excess`, draw it with `.plot(image)`, or pass `per_class=True` for the class-level interaction matrices in `.per_class`. When both sides are boxes MOTe is computed exactly without rasterising; otherwise both are drawn onto a shared canvas whose longest side is `max_canvas` pixels (2000 by default). A pixel is filled when its centre lies inside a shape, for boxes and polygons alike, so a rectangle scores the same either way. (Some tools, such as PIL, also fill the pixels a polygon's edge passes through; masks drawn that way come out about a pixel larger all round.) A page with no SSUs has Missing, Overlap and Trespass of 0.

For an alternative visual overview of what the different elements of the MOTe error mean please see [`notebooks/metrics_exploration.py`](notebooks/metrics_exploration.py).

## The Character Error Vector

The CEV compares four bags of characters, so reading order never matters. Which bags you can build determines which components you get:

| Symbol | Argument | What it is |
|---|---|---|
| $Q$ | `gt` | all ground-truth characters on the page |
| $S$ | `ocr` | OCR run on the **predicted** regions |
| $S^*$ | `ocr_on_gt` | OCR run on the **ground-truth** regions (optional) |
| $R$ | `gt` as `GroundTruthChars`, plus `preds` | ground-truth characters falling inside the predicted regions |

From those come `d_total` (the whole pipeline), `d_ocr` (OCR given perfect regions), and, with character positions, `d_pars` (parsing alone) and `d_int` (their interaction).

**With text only**, pass the ground truth as the page's text, or one string per SSU:

```python
from mote_error import cev

ocr = [pytesseract.image_to_string(c) for c in preds.crops(image)]          # S
ocr_gt = [pytesseract.image_to_string(c) for c in gt_crops]                 # S*, optional

result = cev(gt_text, ocr, ocr_on_gt=ocr_gt, preds=preds)
print(result.d_ocr, result.d_total)
```

`preds.crops(image)` cuts out each predicted region in order, so any OCR engine gives the per-region strings in one line. `d_ocr` and `d_total` are enough to triage: combining MOTe with the ratio `d_ocr / d_total` predicts the dominant error source with an F1 of 0.91. When `gt` and `ocr_on_gt` are per-SSU lists, `d_ocr` also gets a micro score, in which errors in one SSU cannot cancel errors in another.

**With character positions**, pass a `GroundTruthChars`, one OCR string per predicted region, and the predictions. `ocr_on_gt` is then a dict of SSU id to text:

```python
gt_chars = GroundTruthChars.from_char_table(chars, image_size=(w, h))
result = cev(gt_chars, ocr, ocr_on_gt={1: "...", 2: "..."}, preds=preds)
print(result.d_pars, result.d_ocr, result.d_int, result.d_total)
```

`result.spacer` holds the SpACER scores, macro and micro; `result.cdd` holds the CDD scores (a Jensen–Shannon distance between character distributions). Components whose inputs are absent are `None`. In character mode spaces and line breaks are dropped before counting (`ignore_whitespace=True`), since layout whitespace is rarely meaningful and character tables do not record it. Pass `mode="word"` for word-level scores.

## The Character Parsing Error

`cpe(gt_chars, preds)` measures the character error caused by parsing alone, assuming perfect OCR. Every prediction containing a ground-truth character emits it once, and each emission is labelled `correct`, `overlap`, `trespass` or `overlap_trespass`; characters never emitted are `missing`. CPE is the number of erroneous events per ground-truth character, and can exceed 1.

```python
from mote_error import cpe, GroundTruthChars

result = cpe(GroundTruthChars.from_char_table(chars, image_size=(w, h)), preds)
print(result.page.cpe, result.page.missing_rate, result.page.correct_rate)
for ssu_id, counts in result.ranked():                # worst SSU first
    print(ssu_id, counts.cpe, counts.received_rate)
```

Where character positions exist, CPE measures the exact character cost of the layout, which MOTe estimates by area. CPE should not be compared with `d_ocr`: it tracks identified characters, whereas the CEV compares anonymous counts.

## The low-level toolkit

`mote_error.core` has the array-level functions behind the three metrics, for custom canvases, your own rasterisation or dataset-level pooling:

| Area | Functions |
|---|---|
| MOTe | `mote(gt_ssu_map, masks)` or `mote(GTBoxes, boxes)`, with `weight_missing`, `weight_overlap`, `weight_trespass`; `missing`, `coverage`, `overlap`, `trespass`, `excess`, `mote_class` |
| CEV | `spacer`, `spacer_micro`, `pool_spacer`, `spacer_decomp`, `cdd_decomp`, `spacer_decomp_spatial`, `cdd_decomp_spatial`, `assign_to_gt`, `jsd_distance`, `text_to_counter` |
| CPE | `cpe(RegionChars, regions)`, `pool_cpe` |
| Rasterising | `compute_canvas`, `boxes_to_gt_ssu_map`, `boxes_to_pred_masks`, `boxes_to_region_pixels` |
| Visualisation | `compute_mote_masks`, `visualize_mote_states`, `compute_class_masks`, `visualize_class_masks` |
| Baselines | `iou`, `mean_iou`, `f1` (the instance-matching metrics MOTe is compared against in the paper) |

```python
from mote_error.core import mote, boxes_to_gt_ssu_map, boxes_to_pred_masks, compute_canvas
```

## Datasets

The library includes loaders for the datasets used in the two papers, all sharing one annotation format:

```python
from mote_error.dataset import (
    NCSEDataset, DocLayNetDataset, HNLA2013Dataset,
    SpiritualistDataset, HierTextDataset, DocBankDataset,
)

# DocLayNetDataset needs: pip install "mote_error[datasets]"

# Bundled toy example (no download required)
from mote_error import load_limerick_example
chars, image, pred_boxes = load_limerick_example()

# Bundled real page: The Spiritualist, 3 Dec 1869, p. 15, with hand-corrected
# word-level ground truth (ALTO) and Granite Docling and Tesseract output
from mote_error import load_spiritualist_example
ex = load_spiritualist_example()   # .image, .regions, .words, .chars, .predictions
```

The Spiritualist page's model outputs were produced on the full-resolution colour scan; the bundled image is a smaller greyscale copy for display, so running a model on it will not reproduce them.

## Examples

The primary interactive example is the Marimo notebook at [`notebooks/limerick_analysis.py`](notebooks/limerick_analysis.py). It demonstrates:

- Visualising SSU, line, and character-level bounding boxes
- The granularity-mismatch problem and how MOTe handles it
- Side-by-side comparison of MOTe, F1, and mean IoU
- MOTe pixel-state visualisation

To run the notebook (requires [Marimo](https://marimo.io)):

```bash
pip install marimo
marimo edit notebooks/limerick_analysis.py
```

### End-to-end walkthrough on a real dataset

There are two tutorial notebooks, covering MOTe and CEV that provide hands on experience of the metrics. The tutorials use the `marimo` library, the NCSEv2 test set and require a GPU. A 1-click reproducible lightning.ai studio is available to run for free [here](https://lightning.ai/the3tc/templates/cotescore-library-tutorial)

1. [`notebooks/Tutorial_1_the_MOTe.py`](notebooks/Tutorial_1_the_MOTe.py) — scores two layout
   models (DocLayout-YOLO and Docling Heron) with MOTe, compares it against F1 and mean IoU,
   and writes a folder of MOTe pixel-state diagnostics per model.
2. [`notebooks/Tutorial_2_the_CEV.py`](notebooks/Tutorial_2_the_CEV.py) — runs EasyOCR and
   Tesseract over both models' regions and scores them with the CEV (SpACER and CDD), then uses
   MOTe together with `d_ocr / d_total` to attribute each page's error to parsing or to OCR.

Both notebooks take the images folder and the ground-truth CSV as plain string paths at the top,
so they can be pointed at your own dataset. The layout models need a GPU and the
`doclayout-yolo`, `easyocr` and `pytesseract` packages (plus the `tesseract` binary).

```bash
marimo edit notebooks/Tutorial_1_the_MOTe.py
marimo edit notebooks/Tutorial_2_the_CEV.py
```

## Optional extras — running the benchmark models

Only needed if you want to run the document layout models yourself, for example to reproduce the papers' benchmarks. Scoring existing predictions needs none of this.

The benchmarking extras include either PyTorch or PaddlePaddle — **do not install both in the same environment**. These frameworks require different CUDA versions and will conflict:

| Extra | Use case | GPU framework |
|---|---|---|
| `mote_error[benchmarks]` | Torch-based DLA models (DocLayout-YOLO, Heron) | PyTorch |
| `mote_error[paddle-benchmark]` | PaddleOCR / PP-DocLayout | PaddlePaddle |

```bash
# Torch-based benchmarks
pip install "mote_error[benchmarks]"

# PaddlePaddle benchmarks (install PaddlePaddle first, separately)
# See: https://www.paddlepaddle.org.cn/install/quick
pip install "mote_error[paddle-benchmark]"
```

> **Note:** PaddlePaddle must be installed before `mote_error[paddle-benchmark]` — it is not listed as a pip dependency because the correct wheel depends on your CUDA version. Follow the [PaddlePaddle installation guide](https://www.paddlepaddle.org.cn/install/quick) to get the right version.

## Questions and Bug Reports

If you have questions, find a bug, or want to request a feature, please [open an issue](https://github.com/THE-3TC/mote_error/issues) on GitHub.

## Citation

If you use mote_error in your research, please cite the paper for the metric you used.

**MOTe** — layout parsing. MOTe reframes the COTe score from this paper as an error (`MOTe = 1 − COTe`); until the MOTe preprint is on arxiv, please cite:

Bourne, Jonathan, Mwiza Simbeye, and Ishtar Govia. “MOTe Error: A Decomposable Framework for Evaluating Document Layout Analysis Models.” arXiv:2603.12718. Preprint, arXiv, March 13, 2026. https://doi.org/10.48550/arXiv.2603.12718.


```bibtex
@misc{bourne2026cote,
  title         = {{MOTe} Error: A Decomposable Framework for Evaluating {Document Layout Analysis} Models},
  author        = {Bourne, Jonathan and Simbeye, Mwiza and Govia, Ishtar},
  year          = {2026},
  month         = mar,
  publisher     = {arXiv},
  doi           = {10.48550/arXiv.2603.12718},
}
```

**CEV / SpACER** — page-level OCR:

Bourne, Jonathan, Mwiza Simbeye, and Joseph Nockels. "The Character Error Vector: Decomposable Errors for Page-Level OCR Evaluation." arXiv:2604.06160. Preprint, arXiv, April 2026. https://doi.org/10.48550/arXiv.2604.06160.

```bibtex
@misc{bourne2026charactererrorvector,
  title         = {The {Character Error Vector}: Decomposable errors for page-level {OCR} evaluation},
  author        = {Bourne, Jonathan and Simbeye, Mwiza and Nockels, Joseph},
  year          = {2026},
  month         = apr,
  eprint        = {2604.06160},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  doi           = {10.48550/arXiv.2604.06160},
}
```
