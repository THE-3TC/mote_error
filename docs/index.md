# mote_error

![mote_error](mote_error_banner.svg){ width="600" }

**Decomposable evaluation metrics for document understanding pipelines.** The
MOTe error for layout parsing, and the Character Error Vector for page-level
OCR.

Document understanding pipelines usually have two stages. Layout parsing
splits the page into regions (*where is the text?*); OCR transcribes them
(*what does the text say?*). When the final text is poor, conventional
metrics struggle to say which stage was at fault. mote_error's metrics
decompose the error so they can.

| Measure | Question | Unit | OCR? |
|---|---|---|---|
| MOTe | How well does the layout match the ground truth? | area | no |
| CEV (SpACER, CDD) | How many character errors on the page, and how many are due to parsing, to OCR, or to both? | anonymous character counts | measured |
| CPE | How many character errors does the layout cause, and of which kind? | identified characters | assumed perfect |

```bash
pip install mote_error
```

mote_error reads PAGE, ALTO, METS/ALTO and DocLang files, and works out
the structural units MOTe needs from the classes these files record, so
existing ground truth from Transkribus, eScriptorium, Docling or a library's
digitisation can be scored as it is (see
[Where SSUs come from](concepts.md#where-ssus-come-from)). Whole folders
of these files can be scored from the
[command line](command-line.md), without writing any Python.

Start with [Getting started](getting-started.md), which scores a real
newspaper page bundled with the library, then see
[Which metric?](which-metric.md) for what your ground truth allows.

For the ideas behind the metrics, there are blog posts on the
[MOTe error](https://the-3tc.github.io/blog/mote-error/) and the
[CEV](https://the-3tc.github.io/blog/cev-score/).
