# Comparing models

This example scores three parses of the same page with every measure in
the mote_error library, and shows what each says. The page is from *The Spiritualist*,
3 December 1869, page 15, and is bundled with the library:

- **Granite Docling V2 2B**: IBM's vision-language model, run on the scan.
- **Tesseract**: Tesseract 5.3.4's own layout analysis and OCR.
- **Synthetic**: a hand-made parse with every layout error in it (see
  [Getting started](../getting-started.md#see-where-the-errors-are)).

```python
import pandas as pd
from mote_error import GroundTruthChars, cev, cpe, load_spiritualist_example, mote

example = load_spiritualist_example()
gt = example.regions.to_ground_truth()
parses = {
    "Granite Docling": example.predictions["granite_docling"].to_predictions(),
    "Tesseract": example.predictions["tesseract"].to_predictions(),
    "Synthetic": example.synthetic,
}
```

## Layout: MOTe

```python
scores = pd.DataFrame({name: mote(gt, preds).as_dict() for name, preds in parses.items()}).T
print(scores.round(3).to_string())
```

```text
                  mote  missing  overlap  trespass  excess
Granite Docling  0.034    0.031    0.002     0.002   0.017
Tesseract        0.060    0.051    0.007     0.002   0.006
Synthetic        0.226    0.078    0.068     0.081   0.274
```

Both models parse this page well: what little they get wrong is mostly
Missing. The synthetic parse makes every kind of error.

![MOTe states for Tesseract on page 15](../images/generated/spiritualist_p15_tesseract.png)

*Tesseract's parse. The few grey patches are the text it missed.*

## Layout, by character: CPE

MOTe measures parsing error in terms of area, and is correlated with
character error (see [the MOTe paper](https://arxiv.org/abs/2603.12718) for
more details). CPE counts the parsing error directly in characters, broken
down into the MOTe error types: each ground-truth character is missed,
covered more than once, or taken into another SSU's region. CPE needs each character's position, which in the
example is inferred from the word boxes.

CPE only measures parsing error and does not measure OCR error.

```python
gt_chars = GroundTruthChars.from_char_table(example.chars, image_size=example.regions.image_size)
for name, preds in parses.items():
    print(name, cpe(gt_chars, preds))
```

```text
Granite Docling CPE=0.008  (Missing=0.004  Overlap=0.004  Trespass=0.000  Overlap+Trespass=0.000)  of 24672 characters
Tesseract CPE=0.009  (Missing=0.003  Overlap=0.006  Trespass=0.000  Overlap+Trespass=0.000)  of 24672 characters
Synthetic CPE=0.227  (Missing=0.071  Overlap=0.066  Trespass=0.081  Overlap+Trespass=0.009)  of 24672 characters
```

The scores are rates: errors per ground-truth character. The synthetic
parse's CPE of 0.227 sits close to its MOTe of 0.226, as the area and the
characters it gets wrong go together on this page of even, dense text.

The raw counts are there too, in `as_dict()` (as `n_missing`,
`n_overlap`, ...) or in `.page`:

```python
counts = cpe(gt_chars, example.synthetic).page
print(counts.missing, "missing,", counts.overlap, "read twice,", counts.trespass, "in the wrong SSU")
```

```text
1747 missing, 1629 read twice, 2007 in the wrong SSU
```

Of the page's 24,672 characters, the synthetic parse loses 1,747, reads
1,629 twice and puts 2,007 in the wrong SSU; each model gets about two
hundred wrong.

## Text: the CEV

The CEV scores the text that comes out of the pipeline. It compares bags of
characters, so does not require reading order.

### Ground-truth text at page-level only: `d_total`

With the page's ground-truth text and the OCR of the predicted regions, the
CEV gives `d_total`, the whole pipeline's character error:

```python
gt_text = list(example.gt_text.values())        # one string per SSU
for name, key in [("Granite Docling", "granite_docling"), ("Tesseract", "tesseract")]:
    print(name, cev(gt_text, example.predictions[key].texts))
```

```text
Granite Docling SpACER  d_total=0.003
Tesseract SpACER  d_total=0.016
```

### With OCR of the ground-truth regions: `d_ocr`

If the same OCR engine is also run on the ground-truth regions, the CEV can be used to infer whether OCR error or parsing error is the biggest issue in the pipeline by finding the ratio of `d_ocr` to `d_total`. The example has Tesseract's OCR of each ground-truth SSU, so this works for Tesseract:

```python
tesseract = example.predictions["tesseract"]
result = cev(gt_text, tesseract.texts, ocr_on_gt=list(example.ocr_on_gt.values()))
print(result)
```

```text
SpACER  d_ocr=0.014  d_total=0.016
```

Tesseract's OCR makes almost all of its pipeline's error: `d_ocr` is close
to `d_total`, so its layout costs little. As was shown in the [the CEV paper](https://arxiv.org/abs/2604.06160v1), if `d_ocr`/`d_total`>0.5 then ocr is likely the biggest issue, otherwise it is likely parsing.

### With character positions: all four components

Character positions give the bag of characters each predicted region
would hold if its OCR were perfect, and with it the two remaining
components: `d_pars`, the layout's own error, and `d_int`, the interaction
(see [Concepts](../concepts.md#the-character-error-vector)). 
Here the same engine, Tesseract, reads its own regions and the synthetic boxes:

```python
runs = {
    "Tesseract": (tesseract.to_predictions(), tesseract.texts),
    "Synthetic": (example.synthetic, example.synthetic_ocr),
}
rows = {}
for name, (preds, ocr) in runs.items():
    result = cev(gt_chars, ocr, preds=preds, ocr_on_gt=example.ocr_on_gt)
    print(name, result)
    rows[name] = result.as_dict()
```

```text
Tesseract SpACER  d_pars=0.004  d_ocr=0.014  d_int=0.019  d_total=0.016
Synthetic SpACER  d_pars=0.015  d_ocr=0.014  d_int=0.016  d_total=0.026
```

`d_ocr` is the same for both, as it should be: the same engine on the same
ground-truth regions. The broken layout shows in `d_pars`, nearly four
times Tesseract's, and in `d_total`. With character positions, the parsing and OCR errors can be compared
directly to find out which matters more. For the synthetic parse they are
similar (`d_pars` 0.015, `d_ocr` 0.014), so both would be worth
improving.

### Macro and micro

The scores above are **macro**: the whole page is one bag of characters. A
character in the wrong SSU still counts as correct, as long as it is
somewhere on the page. The **micro** scores work SSU by SSU, so they catch
it:

```python
table = pd.DataFrame(rows).T
print(table[["spacer_d_pars", "spacer_d_pars_micro", "spacer_d_total", "spacer_d_total_micro"]].round(3).to_string())
```

```text
           spacer_d_pars  spacer_d_pars_micro  spacer_d_total  spacer_d_total_micro
Tesseract          0.004                0.006           0.016                 0.018
Synthetic          0.015                0.188           0.026                 0.195
```

For Tesseract, macro and micro agree: its regions keep each SSU's text
together. For the synthetic parse, micro `d_total` is 0.195 against a
macro 0.026. Its box across two columns mixes two SSUs' text: few
characters are lost, but many end up in the wrong SSU. That is the
Trespass MOTe and CPE reported, seen in the final extracted text.

### CDD

Every CEV result also holds the **CDD**, the same split as a distance
between character distributions (Jensen–Shannon), in `result.cdd` and the
`cdd_` columns of `as_dict()`:

```python
print(table[["cdd_d_pars", "cdd_d_ocr", "cdd_d_int", "cdd_d_total"]].round(3).to_string())
```

```text
           cdd_d_pars  cdd_d_ocr  cdd_d_int  cdd_d_total
Tesseract       0.004      0.062      0.051        0.051
Synthetic       0.020      0.062      0.064        0.063
```

## Summary

| | MOTe | CPE says | CEV says |
|---|---|---|---|
| Granite Docling | 0.034 | ~190 characters incorrect | `d_total` 0.003 |
| Tesseract | 0.060 | ~220 characters incorrect | layout is cheap; OCR is most of the error |
| Synthetic | 0.226 | ~5,600 characters incorrect | layout error, and text in the wrong SSU (micro 0.195) |
