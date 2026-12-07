# Reproducing the papers

Scoring predictions you already have needs only `pip install mote_error`.
This page covers what reproducing the papers' experiments needs on top of
that: the datasets, the layout models and the tutorial notebooks.

## Datasets

`mote_error.dataset` has loaders for the datasets used in the two papers.
Each one gives pages in the same form: `{"image_path", "annotations",
"filename"}`. Each annotation is a dict with `x`, `y`, `width`, `height`,
`class` and `ssu_id`. The data itself is downloaded separately; each loader
takes the paths to it.

| Loader | Dataset | Ground truth |
|---|---|---|
| `NCSEDataset` | NCSE v2, 19th-century English periodicals (test set) | a CSV of SSU-tagged boxes |
| `DocLayNetDataset` | DocLayNet, from HuggingFace parquet files | needs `pip install "mote_error[datasets]"` |
| `HNLA2013Dataset` | HNLA2013 historical newspapers | SSU-tagged PAGE XML |
| `SpiritualistDataset` | *The Spiritualist* (NLS) | SSU-tagged Transkribus ALTO |
| `HierTextDataset` | HierText | lines, grouped into SSUs by paragraph |
| `DocBankDataset` | a DocBank subset | a CSV of SSU-level regions |

```py
from mote_error.dataset import NCSEDataset

dataset = NCSEDataset("data/ncsev2", csv_filename="ncse_testset_bboxes.csv", images_subdir="images")
dataset.load()
page = dataset[0]          # {"image_path", "annotations", "filename"}
```

For your own data, the [readers](reference/readers.md) and
[converters](reference/inputs.md) are the better route. The loaders exist
to reproduce the papers.

## Layout models

The layout models used in the papers are in the repository's `models/`
folder. They are not part of the installed package, so run them from a
clone of the repository. Their dependencies are optional extras. Use either
PyTorch or PaddlePaddle, and **do not install both in one environment**,
because they need different CUDA versions:

| Extra | Models | Framework |
|---|---|---|
| `mote_error[benchmarks]` | DocLayout-YOLO, Docling Heron, LayoutLMv3, Mask2Former | PyTorch |
| `mote_error[paddle-benchmark]` | PP-DocLayout | PaddlePaddle |

```bash
pip install "mote_error[benchmarks]"
```

PaddlePaddle itself is not a pip dependency, because the right wheel
depends on your CUDA version. Install it first, following the
[PaddlePaddle guide](https://www.paddlepaddle.org.cn/install/quick), then
run `pip install "mote_error[paddle-benchmark]"`.

## Tutorial notebooks

Two [marimo](https://marimo.io) notebooks in the repository's `notebooks/`
folder walk through the metrics on the NCSE v2 test set. Both need a GPU.

1. `Tutorial_1_the_MOTe.py` scores two layout models (DocLayout-YOLO and
   Docling Heron) with MOTe, compares it with F1 and mean IoU, and writes
   a figure of MOTe's pixel states for each page.
2. `Tutorial_2_the_CEV.py` runs EasyOCR and Tesseract over both models'
   regions and scores them with the CEV. It then combines MOTe with
   `d_ocr / d_total` to attribute each page's error to parsing or to OCR.
   It reads the first notebook's predictions, so run that one first.

Both take the images folder and the ground-truth CSV as paths at the top,
so they can be pointed at your own data. They need the `benchmarks` extra,
plus `easyocr`, `pytesseract` and the `tesseract` program.

```bash
pip install marimo
marimo edit notebooks/Tutorial_1_the_MOTe.py
marimo edit notebooks/Tutorial_2_the_CEV.py
```

`notebooks/limerick_analysis.py` needs no GPU and no downloads. It uses the
bundled limerick example to show how MOTe handles ground truth and
predictions drawn at different granularities, compared with F1 and
mean IoU.

## Text normalisation

The library's metrics do not normalise text (case, Unicode forms, quotes,
dashes). The CEV paper normalised text before scoring, so its published
scores are lower than the library's would be on the same output. To
reproduce them, use the paper's own code. To normalise your own text, use a
dedicated tool such as
[stringalign](https://pypi.org/project/stringalign/).
