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
- [x] PAGE / ALTO readers: `read_page_xml` and `read_alto` return `TextRegions`
      (`.to_predictions()`, `.to_ground_truth()`, `.texts`).
  - `level="region" | "line" | "word"` (`TextRegion` / `TextBlock` by default).
    This setting exists only for formats with a region hierarchy.
  - ALTO units are read from `MeasurementUnit`. For `mm10` / `inch1200`,
    the user passes `image_size` and the scale comes from the `<Page>`
    dimensions. Document this briefly.
  - Multiple readings: highest confidence first, then `index="1"`, or an index
    the user names.
- [x] One SSU tagger for every reader: `tag_ssus(page)`. Same class,
      consecutive in reading order and stacked with a small gap means same SSU.
      Classes come only from the file (PAGE `type`, ALTO `TAGREFS`); an error
      otherwise. The old heuristic PAGE and ALTO taggers moved to
      `scripts/legacy_ssu_taggers`.
- [x] Multi-page ALTO (`page=`, `read_alto_pages`), ALTO `<Shape>` polygons,
      repeated `custom` keys.
- [x] Pixel-centre rasterisation for polygons and boxes alike.
- [x] METS reader: `read_mets` / `read_mets_pages`. Articles from the logical
      structMap become `reading_order` groups and `div TYPE`s become classes,
      so `tag_ssus` splits articles into SSUs but never joins two.
- [x] DocLang reader: `read_doclang` / `read_doclang_pages`, for `.dclg` and
      `.dclx`. Located elements are regions classed by element name; threads
      are kept as attributes but do not join SSUs.
- [x] Non-text regions (images, graphics, tables' frames) read by default in
      every reader, each its own SSU; `text_only=True` for the old behaviour.
- [x] DataFrame converters (`TextRegions.from_dataframe`, `pages_from_dataframe`,
      `to_dataframe`) and writers (`write_page_xml`, `write_alto`), validated
      against the official schemas, SSUs included; readers fill `ssu_ids`.
- [x] DocLang writer (`write_doclang`, `.dclg` and `.dclx`), validated against
      the DocLang project's 0.11 XSD.
- [x] Tables are one region and one SSU (`TextRegions.is_table`), their text
      the table as CSV laid out from PAGE `TableCellRole` / Transkribus
      `TableCell` / DocLang OTSL. Writers save the CSV only; structure is left
      to the formats' own tools.
- [x] Slimmer core dependencies: plotnine (notebooks only) moved to
      `benchmarks`, `datasets` (DocLayNet loader only) to a `datasets` extra.
- [ ] Check the readers against real files, kept as small fixtures: Docling
      (DocLang), Tesseract (ALTO), Transkribus (PAGE), a Europeana newspaper
      (METS/ALTO), a real Ultralytics run. Details in the "Check ..." items in
      Later. Do this before building any further interfaces.
  - [x] Europeana Newspapers PAGE GT (Berlin State Library, CC0; one page
        in `tests/data/europeana`): boxes sound; `UnorderedGroup`s
        in `<ReadingOrder>` (adverts, notices) were ignored, so their regions
        each became an SSU. Now read as groups, in file order.
  - [x] ALTO and METS: Transkribus ALTO (The Spiritualist GT) reads as is.
        National Library of Scotland METS/ALTO (pdfalto): its ALTO has no
        TextBlocks, so `level="region"` now raises pointing to `level="line"`;
        its METS links a remote non-ALTO XML before the ALTO, so groups whose
        `USE` names ALTO now win. Its METS has no logical structMap, so
        articles are still untested on real data. One issue's METS and one
        page's ALTO are in `tests/data/nls`.
  - [x] DocLang: real Granite Docling v2 output (The Spiritualist p. 15) reads
        cleanly and lines up with the scan; in `tests/data/granite`. Not yet
        checked: Docling's own (non-VLM) export, `.dclx` archives, multi-page.
  - [x] Tesseract 5.3 ALTO (same page): reads cleanly. Its column and
        section rules are `GraphicalElement`s, which ALTO defines as
        separators, so they are no longer read as regions (they were adding
        Overlap and Trespass). Not committed as a fixture (800 KB).
- [ ] Release 0.4.0: version bump, changelog, migration notes for cotescore and
      0.3 users.
- [ ] Docs site, organised by what data you have (regions only, or character
      positions too).

## Later

- [ ] Line-level DataFrames (one row per line, with its block): write real,
      positioned `TextLine`s in PAGE and ALTO.
- [ ] `read_doclang` is checked on one real Granite page only (spec v0.11 is
      pre-1.0 and may change): try Docling's own export and a `.dclx`.
- [ ] Check `read_mets` against a real METS/ALTO issue (Europeana Newspapers,
      BnL, ...). Tested only on a synthetic fixture so far.
- [ ] METS: `area` ranges (`BEGIN`...`END`), PAGE files linked from METS,
      `image_size` from the image fileGrp.
- [ ] Confirm `cev(ignore_whitespace=True)` as the default. No whitespace stripping was found in
      the repo's experiment code, so check whether it changes the published
      numbers.
- [ ] A real-library check of `Predictions.from_ultralytics` (only tested
      against stand-in objects so far). The CPU YOLO example would do this.
- [ ] Maybe a table-structure metric (TEDS). It would need the readers to
      keep cell structure (spans, headers), which they now read only to lay
      out the CSV.
- [ ] hOCR reader.
- [ ] MOTe for natural scenes: `GroundTruth.from_coco_panoptic` and a docs page.
      Keep `GroundTruth` free of document-only fields so this stays a converter
      addition.
- [ ] Maybe a MOTe CLI over PAGE / ALTO / METS / DocLang folders, once real
      datasets have been tried. Sketch: formats read from the files' root
      elements, files paired by name and pages in order (equal page counts
      required; DocLang is usually one file per document), GT SSUs from the
      file or `tag_ssus`, never one per region by default.
- [ ] Recipes for OCR engines (Tesseract, EasyOCR) as docs examples, not code.
