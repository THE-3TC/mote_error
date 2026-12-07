<p align="center">
  <img src="https://raw.githubusercontent.com/THE-3TC/mote_error/main/docs/mote_error_banner.svg"
       alt="mote_error" width="700">
</p>

**Decomposable evaluation metrics for document understanding pipelines: the MOTe error for layout parsing, and the Character Error Vector for page-level OCR.**

[![PyPI version](https://img.shields.io/pypi/v/mote_error)](https://pypi.org/project/mote_error/)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Docs](https://img.shields.io/badge/docs-mote.the3tc.ai-blue)](https://mote.the3tc.ai/)

**Documentation: [mote.the3tc.ai](https://mote.the3tc.ai/)**

## What it measures

Document understanding pipelines usually have two stages. Layout parsing splits the page into regions (*where is the text?*); OCR transcribes them (*what does the text say?*). When the final text is poor, conventional metrics struggle to say which stage was at fault. mote_error's metrics decompose the error so they can.

| Measure | Question | Unit | OCR? |
|---|---|---|---|
| MOTe | How well does the layout match the ground truth? | area | no |
| CEV (SpACER, CDD) | How many character errors on the page, and how many are due to parsing, to OCR, or to both? | anonymous character counts | measured |
| CPE | How many character errors does the layout cause, and of which kind? | identified characters | assumed perfect |

- **MOTe** = **M**issing + **O**verlap + **T**respass, each a share of the ground-truth area, with **e**xcess (predictions on background) reported alongside. 0 is a perfect parse. Trespass is measured against *structural semantic units* (SSUs), such as paragraphs and articles, rather than against boxes, so a model is not penalised for drawing boxes at a different granularity.
- **The CEV** compares bags of characters, so it needs no alignment and works even when the reading order is wrong. It splits a page's error into parsing, OCR and their interaction.

## Install

```bash
pip install mote_error
```

## Quick start

The library ships with a real page: *The Spiritualist*, 3 December 1869, p. 15, with hand-corrected ground truth and the output of Granite Docling and Tesseract.

```python
from mote_error import load_spiritualist_example, mote

example = load_spiritualist_example()
gt = example.regions.to_ground_truth()

for name, page in example.predictions.items():
    print(name, mote(gt, page.to_predictions()))
```

```text
granite_docling MOTe=0.034  (Missing=0.031  Overlap=0.002  Trespass=0.002)  Excess=0.017
tesseract MOTe=0.060  (Missing=0.051  Overlap=0.007  Trespass=0.002)  Excess=0.006
```

`result.plot(image)` shows where the errors are:

![MOTe pixel-state visualisation showing Covered, Missing, Overlap, Trespass and Excess regions](https://raw.githubusercontent.com/THE-3TC/mote_error/main/docs/example_mote_components.png)

*Each pixel is Covered (green), Overlap (yellow), Trespass (red), Trespass and Overlap (purple), Missing (grey) or Excess (blue).*

## Your files, as they are

mote_error reads **PAGE, ALTO, METS/ALTO and DocLang** files, and takes Ultralytics, COCO and HuggingFace output directly. MOTe's SSUs come from the file, are inferred from the classes these formats record (`tag_ssus`), or are one per region, so existing ground truth from Transkribus, eScriptorium, Docling or a library's digitisation can be scored as it is. See the [recipes](https://mote.the3tc.ai/examples/recipes/).

Whole folders can be scored from the command line, without writing Python:

```sh
mote-error mote ground_truth/ predictions/ --ssus infer --out scores.csv   # MOTe against ground truth
mote-error coverage predictions/                                          # no ground truth: coverage and overlap
```

## Documentation

- [Getting started](https://mote.the3tc.ai/getting-started/): the bundled page, scored with every metric
- [Which metric?](https://mote.the3tc.ai/which-metric/): what your ground truth allows
- [Command line](https://mote.the3tc.ai/command-line/)
- [Recipes](https://mote.the3tc.ai/examples/recipes/): copy-paste code for common tasks
- [API reference](https://mote.the3tc.ai/reference/metrics/)
- [Reproducing the papers](https://mote.the3tc.ai/reproducing/): datasets, benchmark models and the tutorial notebooks

For the ideas behind the metrics, there are blog posts on the [MOTe error](https://the-3tc.github.io/blog/mote-error/) and the [CEV](https://the-3tc.github.io/blog/cev-score/).

## Questions and Bug Reports

If you have questions, find a bug, or want to request a feature, please [open an issue](https://github.com/THE-3TC/mote_error/issues) on GitHub.

## Citation

If you use mote_error in your research, please cite the paper for the metric you used.

**MOTe** — layout parsing:

Bourne, Jonathan, Mwiza Simbeye, and Ishtar Govia. “MOTe Error: A Decomposable Framework for Evaluating Document Layout Analysis Models.” arXiv:2603.12718. Preprint, arXiv, March 13, 2026. https://doi.org/10.48550/arXiv.2603.12718.


```bibtex
@misc{bourne2026mote,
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
