# Changelog

mote_error is below 1.0, so a minor release can change the API. The
top-level API (`mote`, `cpe`, `cev` and their inputs) is the part we try
hardest to keep stable. `mote_error.core` may change more freely.

## [0.4.0] - 2026-12-07

This release reorganises the library around one simple API, reads the
common document formats, and adds a command line and a documentation site.
It breaks code written for 0.1.1: see
[Upgrading from 0.1.1](#upgrading-from-011) below.

### Added

- **Top-level metrics.** `mote(gt, preds)`, `cpe(gt_chars, preds)` and
  `cev(...)` each score one page and return their own result type. Printing a
  result gives a one-line summary, `.as_dict()` gives the scores for a
  DataFrame row, and `MOTeResult.plot(image)` draws where the errors are.
  `mote(..., per_class=True)` adds per-class MOTe.
- **Inputs.** `GroundTruth`, `GroundTruthChars` and `Predictions` hold one
  page each. They are built with named converters: boxes in any common
  format, masks, polygons, Ultralytics results, YOLO label files, COCO,
  HuggingFace detection and segmentation, and character tables. Predictions
  made on a differently sized image are rescaled to the ground truth.
- **CPE (Character Parsing Error).** `cpe(gt_chars, preds)` counts what the
  layout alone does to each ground-truth character: missing, read twice
  (Overlap), put in the wrong SSU (Trespass), or both. Rates are per
  ground-truth character, and the raw counts are kept as well.
  `mote_error.core.pool_cpe` pools pages.
- **CEV, two routes.** With ground-truth text, `cev` gives `d_total`, and
  `d_ocr` when the OCR of the ground-truth regions is given too. With
  character positions (`GroundTruthChars`) it gives all four components.
  `mode="word"` gives the word-level variant (SpAWER). Spaces and line
  breaks are ignored by default (`ignore_whitespace=True`). No other text
  normalisation is done.
- **`page_coverage(preds)`.** Coverage and overlap of a page with no ground
  truth, for checking a digitisation run.
- **Readers** for PAGE XML (`read_page_xml`), ALTO (`read_alto`,
  `read_alto_pages`), METS/ALTO (`read_mets`, `read_mets_pages`) and DocLang
  (`read_doclang`, `read_doclang_pages`). They return `TextRegions`, which
  converts to ground truth or predictions and holds each region's text.
  - Regions, lines or words (`level=`).
  - ALTO units (`pixel`, `mm10`, `inch1200`), multi-page files and
    `<Shape>` polygons.
  - PAGE reading order, including unordered groups, and alternative
    readings.
  - METS articles, as reading-order groups.
  - Non-text regions (images, graphics) are read too, each as its own SSU.
    Pass `text_only=True` to leave them out.
  - A table is one region, with its text written as CSV.
  - The readers were checked on real files from Transkribus, Tesseract,
    Granite Docling, Docling, Europeana Newspapers and the National Library
    of Scotland.
- **`tag_ssus(regions)`** infers SSUs from the classes, reading order and
  layout a file records. It never crosses a reading-order group or a METS
  article, and never guesses a class.
- **Writers** for PAGE (`write_page_xml`), ALTO (`write_alto`) and DocLang
  (`write_doclang`), checked against the formats' schemas. SSUs are
  included, and so are positioned lines and words when given (`words=`).
- **DataFrames.** `TextRegions.from_dataframe`, `pages_from_dataframe` and
  `to_dataframe`.
- **`words_to_chars`** estimates character positions from word boxes, so
  word-level ground truth can be used for CPE and the spatial CEV.
- **Example page.** `load_spiritualist_example()` loads a real newspaper
  page (*The Spiritualist*, 3 December 1869, p. 15). It includes:
  - hand-corrected word-level ground truth in ALTO, with a METS file;
  - Granite Docling and Tesseract output;
  - Tesseract's OCR of the ground-truth regions;
  - a deliberately flawed synthetic parse that shows every kind of MOTe
    error.

  `spiritualist_files()` gives the paths to the files.
- **Command line.** `mote-error mote GT PRED` and `mote-error coverage PRED`
  score files or folders of PAGE, ALTO, METS, DocLang or CSV:
  - each file's format is read from the file;
  - ground truth and predictions are paired by file name;
  - `--ssus file|infer|per-region` says where the SSUs come from;
  - a file that can't be read is reported and skipped.

  Also available as `python -m mote_error`.
- **Documentation** at [mote.the3tc.ai](https://mote.the3tc.ai/): getting
  started, concepts, which metric to use, the command line, a worked
  comparison of three parses, recipes, the API reference and how to
  reproduce the papers. The code on its pages is run by the tests.
- `mote_error.core.pool_spacer` and `assign_to_gt` for pooling SpACER over a
  dataset.

### Changed

- **The array-level functions moved to `mote_error.core`.** These are the
  MOTe parts, `iou`, `mean_iou`, `f1`, SpACER and CDD, the class metrics,
  panoptic quality, rasterising and visualisation. The top level is now the
  new API.
- The low-level result `MOTeResult` is now `mote_error.core.MOTeComponents`.
  It is still a named tuple, so `mote, M, O, T, E = core.mote(...)` still
  works. The name `MOTeResult` now belongs to the result of the top-level
  `mote()`.
- **SpACER micro scores are now pooled per ground-truth unit**
  (`SpACERUnit`). Micro values differ from 0.1.1. Macro values do not.
- `spacer_decomp` raises an error when per-box lists have different lengths.
  Before, it silently dropped the extra boxes.
- `cdd_decomp_spatial` returns `None` for `d_ocr` when no OCR of the
  ground-truth regions is given.
- Polygons and boxes are rasterised the same way, by pixel centre.
- `datasets` and `plotnine` are no longer installed by default.
  `DocLayNetDataset` needs `pip install "mote_error[datasets]"`; plotnine
  is in the `benchmarks` extra.

### Removed

- `ALTOSSUTagger`, `assign_alto_ssu` and the PAGE SSU tagger. Use
  `tag_ssus`. The old heuristic taggers are kept in
  `scripts/legacy_ssu_taggers` for reproducing earlier results.

### Upgrading from 0.1.1

Code that used the array-level functions keeps working if it imports them
from `mote_error.core`:

```python
# 0.1.1
from mote_error import mote, spacer_decomp
# now
from mote_error.core import mote, spacer_decomp
```

The new API is shorter, and handles coordinate frames and rasterising for
you:

```python
# 0.1.1
from mote_error import mote
from mote_error.types import GTBoxes

gt = GTBoxes(boxes=gt_xywh, ssu_ids=ssu_ids, image_width=w, image_height=h)
error, M, O, T, E = mote(gt, pred_xywh)

# now
from mote_error import GroundTruth, Predictions, mote

gt = GroundTruth.from_boxes(gt_xywh, "xywh", image_size=(w, h), ssu_ids=ssu_ids)
result = mote(gt, Predictions.from_boxes(pred_xywh, "xywh"))
print(result)            # MOTe=...  (Missing=...  Overlap=...  Trespass=...)  Excess=...
result.mote, result.missing, result.as_dict()
```

For the CEV, `cev(gt_text, ocr, ocr_on_gt=...)` replaces building the
`{"gt", "ocr", "total"}` dict for `spacer_decomp` and `cdd_decomp`. It
returns both SpACER and CDD, and its `as_dict()` keys are `spacer_d_ocr`,
`cdd_d_total` and so on. Unlike the old dict, it ignores whitespace by
default, so scores can change slightly. Pass `ignore_whitespace=False` to
keep whitespace.

If you load SpACER micro scores saved by 0.1.1, recompute them before
comparing them with new ones.

## [0.1.1]

First release under the name mote_error. (0.2 and 0.3 were never released.)
