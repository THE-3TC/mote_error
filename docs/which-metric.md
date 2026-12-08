# Which metric?

The metrics are separate, and which you can use depends on the ground truth
you have.

| Your ground truth | Layout | OCR pipeline |
|---|---|---|
| No ground truth | `page_coverage(preds, image_size)`: coverage and overlap | |
| Regions only (the usual case) | `mote(gt, preds)` | `cev(gt_text, ocr, ocr_on_gt=...)`: `d_ocr` and `d_total` |
| Character positions as well | `cpe(gt_chars, preds)` | `cev(gt_chars, ocr, preds=...)`: all four components |

Each takes one page. Results have `.as_dict()`, so a dataset is
`pd.DataFrame([mote(g, p).as_dict() for g, p in pages])`.

- **MOTe** needs only regions, grouped into structural semantic units
  (SSUs). It replaces F1 for layout: see [Why MOTe, not F1?](why-mote.md). The file readers fill SSUs where the file records them, and
  `tag_ssus` infers them otherwise.
- **CEV** on text needs the page's ground-truth text. Its `d_total` covers
  the whole pipeline; with `ocr_on_gt`, `d_ocr` isolates the OCR stage.
- **CPE** and the **spatial CEV** need each character's position.
  `words_to_chars` infers them from word boxes.

!!! note "Text normalisation"
    The metrics compare text as given, apart from whitespace, which the
    character-level CEV ignores by default. Normalising case, Unicode,
    quotes or dashes is up to you, before scoring. A library such as
    [stringalign](https://pypi.org/project/stringalign/) does this in a
    well-defined way.
