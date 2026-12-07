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
- [x] Check the readers against real files, kept as small fixtures: Docling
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
        cleanly and lines up with the scan; in `tests/data/granite`. Also run
        over all 948 Granite v2 outputs for the Spiritualist (2B and 500M, 49
        pages and 425 crops each, in TheSpiritualist `output/granite`): 930
        read; the 16 failures are malformed XML from the model (bare `&`,
        unclosed CDATA, mismatched tags). Inline formulas and list markers
        read correctly. Docling's own (non-VLM) export also reads fine.
        Not yet checked: `.dclx` archives, multi-page.
  - [x] Tesseract 5.3 ALTO (same page): reads cleanly. Its column and
        section rules are `GraphicalElement`s, which ALTO defines as
        separators, so they are no longer read as regions (they were adding
        Overlap and Trespass). Not committed as a fixture (800 KB).
  - [x] Ultralytics: a real YOLO detection run on p. 15 (CPU) goes through
        `Predictions.from_ultralytics` cleanly, boxes in the image's frame.
- [x] `mote-error` command (`mote` and `coverage`) over files or folders of
      PAGE / ALTO / METS / DocLang / CSV, formats read from the files,
      paired by name, `--ssus file|infer|per-region` (never per region by
      default). Bad files are reported and skipped. Other tools' output goes
      in as CSV. CEV and CPE stay Python-only.
- [x] README slimmed to a landing page (pitch, quick start tested by the docs
      tests, command line, links); the rest lives on the docs site, plus new
      pages for the low-level toolkit (`mote_error.core`, marked as able to
      change in minor releases) and reproducing the papers (datasets,
      benchmark extras, notebooks).
- [x] Tutorial notebooks on the top-level API (`GroundTruth` / `Predictions` /
      `mote` / `result.plot`, `cev`); Lightning studio links removed. Checked
      on NCSE pages without a GPU (model cells not run).
- [ ] Release 0.4.0: version bump, changelog, migration notes for 0.3 users.
- [x] Word-level ground truth: readers record each word's block and line
      (`region_index`, `line_index`), `write_alto(regions, words=...)` writes
      positioned lines and words, and `words_to_chars` infers characters
      (Times-Roman widths; checked against rendered pages in SpACER,
      `measure_positional_cer_v2.py`). `write_alto_words` and
      `read_alto_chars` were dropped before release.
- [x] Positioned words and lines in PAGE too (`write_page_xml(..., words=)`),
      as `write_alto` does; p. 15's ground truth round-trips through it.
- [x] Bundled real page: `load_spiritualist_example()` (The Spiritualist p. 15,
      hand-corrected word-level ALTO, Granite Docling and Tesseract output).
- [x] Removed the three tests that read HNLA2013: its data stays out of tests.
- [x] Docs site, organised by what data you have (regions only, or character
      positions too). Live once DNS and GitHub Pages are set up.

## Later

- [x] `read_doclang` checked on Docling's own export as well as Granite
      output (all the Spiritualist pages read fine). Spec v0.11 is pre-1.0
      and may change. `.dclx` archives are untested on real files.
- [x] `read_mets` is checked on a synthetic fixture, the NLS issue (no
      logical structMap) and our own METS around the p. 15 ground truth
      (`assets/spiritualist_p15/mets.xml`, stories grouped by hand), which
      is enough for now. A real METS/ALTO issue with articles (Europeana
      Newspapers, BnL, ...) would still make a good example.
- [ ] METS: `area` ranges (`BEGIN`...`END`), PAGE files linked from METS,
      `image_size` from the image fileGrp.
- [x] `cev(ignore_whitespace=True)` confirmed as the default: SpACER's
      experiment code strips whitespace too, and character tables record none.
      Text normalisation (case, NFKC, quotes, dashes) is left to the user
      (e.g. stringalign); the paper's normaliser lives in the SpACER repo.
- [ ] Maybe a table-structure metric (TEDS). It would need the readers to
      keep cell structure (spans, headers), which they now read only to lay
      out the CSV.
- [ ] hOCR reader.
- [ ] MOTe for natural scenes: `GroundTruth.from_coco_panoptic` and a docs page.
      Keep `GroundTruth` free of document-only fields so this stays a converter
      addition.
- [ ] Recipes for OCR engines (Tesseract, EasyOCR) as docs examples, not code.
