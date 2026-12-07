# Getting started

```bash
pip install mote_error
```

The library ships with a real page to try it on: *The Spiritualist*,
3 December 1869, page 15, from the National Library of Scotland's open data.
It has hand-corrected word-level ground truth, and the output of two models:
IBM's Granite Docling (a vision-language model) and Tesseract.

## Score the layout: MOTe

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

MOTe is the sum of three errors, each a share of the ground-truth area:

\[
\mathrm{MOTe} = \mathcal{M} + \mathcal{O} + \mathcal{T}
\]

- **Missing**: ground truth that no prediction covers.
- **Overlap**: ground truth covered by more than one prediction.
- **Trespass**: predictions that cross from one structural semantic unit
  (SSU) into another, such as a box that joins two articles.
- **Excess** (reported alongside, not part of the sum): predictions on
  background.

0 is a perfectly parsed page; 1 is a page with no predictions. Both models
parse this page well; Tesseract misses a little more of it.

## See where the errors are

Real models make these errors only faintly on this page, so the example
also includes a hand-made, deliberately flawed parse, `example.synthetic`,
that makes every one of them:

```python
result = mote(gt, example.synthetic)
print(result)
fig = result.plot(example.image)
```

```text
MOTe=0.226  (Missing=0.078  Overlap=0.068  Trespass=0.081)  Excess=0.274
```

![MOTe states for the synthetic parse of page 15](images/generated/spiritualist_p15_synthetic.png)

Each pixel of ground truth is coloured by its state, and so is each
predicted pixel on background:

- **Covered** (green): one box, from the right story.
- **Missing** (grey): no box. The running head, two paragraphs low in
  column 1 and the foot of column 4.
- **Overlap** (yellow): more than one box. Part of column 1 was detected
  twice.
- **Trespass** (red): a box that reaches into another story. One box runs
  across columns 2 and 3, joining two articles; it is assigned to the story
  it covers most of, and the rest is trespass.
- **Overlap and Trespass** (purple): both at once, where a box across
  columns 3 and 4 lies over boxes already there.
- **Excess** (blue): boxes on background, in the right margin and below the
  text. Excess is reported but not added to MOTe.

The same plot works for any parse, e.g.
`mote(gt, example.predictions["tesseract"].to_predictions()).plot(example.image)`.

## Score the text: CEV

The Character Error Vector compares bags of characters, so it does not need
the reading order to be right:

```python
from mote_error import cev

page = example.predictions["granite_docling"]
print(cev(example.regions.texts, [t for t in page.texts if t]))
```

```text
SpACER  d_total=0.003
```

With the OCR of the ground-truth regions too (`ocr_on_gt=`), it separates
OCR error from parsing error. See [Which metric?](which-metric.md).

## Your own data

The same functions take your own files: read the ground truth with
`read_page_xml`, `read_alto`, `read_mets` or `read_doclang`, and convert
model output with `Predictions.from_ultralytics`, `Predictions.from_coco`
and the other converters in the [API reference](reference/inputs.md).
To score folders of files without writing Python, use the
[command line](command-line.md).
