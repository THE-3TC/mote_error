# TODO

Aim: good and broadly usable, not perfect. Cover the common cases and patch
the rest when people ask.

## Now: API restructure

- [x] Top-level `mote(gt, preds)`, `cpe(gt_chars, preds)` and `cev(...)`, each
      returning its own result type. Move the current array-level functions to
      `mote_error.core`. This is a breaking change, which is fine.
- [x] `Predictions` (the existing converters) is the shared input to all three
      metrics.
- [x] `GroundTruth` holds grouped regions only. Character positions move to
      their own `GroundTruthChars` input, used by CPE and the spatial CEV.
- [x] `cev` takes per-region strings, aligned with `preds`, or one string per
      page. It raises on mismatched lengths, unlike `spacer_decomp`, whose
      `zip` drops the extra regions.
- [ ] PAGE / ALTO readers that return `(Predictions, texts)`.
  - `level="region" | "line" | "word"` (`TextRegion` / `TextBlock` by default).
    This setting exists only for formats with a region hierarchy.
  - ALTO units are read from `MeasurementUnit`. For `mm10` / `inch1200`,
    the user passes `image_size` and the scale comes from the `<Page>`
    dimensions. Document this briefly.
  - Multiple readings: highest confidence first, then `index="1"`, or an index
    the user names.
- [ ] Docs site, organised by what data you have (regions only, or character
      positions too).

## Later

- [ ] Confirm `cev(ignore_whitespace=True)` as the default. No whitespace stripping was found in
      the repo's experiment code, so check whether it changes the published
      numbers.
- [ ] A real-library check of `Predictions.from_ultralytics` (only tested
      against stand-in objects so far). The CPU YOLO example would do this.
- [ ] DocLang reader (likely to become a standard for modern OCR output).
- [ ] hOCR reader.
- [ ] MOTe for natural scenes: `GroundTruth.from_coco_panoptic` and a docs page.
      Keep `GroundTruth` free of document-only fields so this stays a converter
      addition.
- [ ] Recipes for OCR engines (Tesseract, EasyOCR) as docs examples, not code.
