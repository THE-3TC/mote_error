# The Spiritualist, 3 December 1869, page 15

A real page of Victorian newsprint, in four columns, with word-level ground
truth and the output of two models. Load it with
`mote_error.load_spiritualist_example()`.

| File | What it is |
|---|---|
| `spiritualist_p15.jpg` | The page, greyscale, at half the scan's resolution (1239 x 1754). |
| `ground_truth.xml` | Word-level ground truth, ALTO 4.4, in the scan's pixels (2479 x 3508). |
| `granite_docling.dclg` | IBM `granite-docling-v2-2b`'s raw DocLang output for the page (vLLM, temperature 0), on DocLang's 512 x 512 grid. |
| `synthetic_boxes.csv` | A hand-made, deliberately flawed parse of the page (not a model's output), in the scan's pixels, each box with the flaw it shows. |
| `tesseract_on_gt.json` | Tesseract 5.3.4's OCR of each ground-truth SSU, read on its own (`--psm 6`), keyed by SSU. |
| `tesseract_on_synthetic.json` | Tesseract 5.3.4's OCR of each box of `synthetic_boxes.csv`, in order. |
| `mets.xml` | The same ground truth as METS/ALTO: a METS file linking `ground_truth.xml` and the image, with the page's stories grouped by hand. Read it with `mote_error.read_mets`. |
| `tesseract.xml` | Tesseract 5.3.4's ALTO output (`tesseract page.jpg out -l eng alto`, default settings), in the scan's pixels. Only the image file name in it was changed. |

The loader rescales all three to the bundled image.

**Both models were run on the full-resolution colour scan (2479 x 3508), not
on the bundled image**, which is a greyscale copy at half the resolution and a
lower JPEG quality, kept small for the package and meant for looking at the
page. Run either model on the bundled image and expect different, probably
worse, output and scores than the files here give.

## The page

From the National Library of Scotland's open data: *The Spiritualist*
newspaper, digitised by the NLS (No Known Copyright).

## The ground truth

- **Words**: 5,176 words, each with its box. They began as a word-level
  transcription. Every place where it differed from an earlier line-level
  transcription of the page was checked against the image by hand and
  corrected, in text and box, and boxes that checks flagged as misplaced
  were redrawn. Boxes are tight to the ink, give or take a few pixels.
- **Lines**: 609. Within a block, in reading order, a new line starts where
  a word begins left of the word before it.
- **Blocks**: 61, in reading order, each box the extent of its words. Their
  classes use DocLang's names: `text`, `heading`, `page_header`, `list`.
- **SSUs**: 17, from `mote_error.tag_ssus`. A block joins the SSU of the
  block before it only when both have the same class and it sits directly
  below, so an article that runs on into the next column is a new SSU
  there: columns are page structure.
- **Characters** are not stored. `load_spiritualist_example()` infers them
  from the word boxes with `mote_error.words_to_chars`, which shares each
  word's box among its characters in proportion to Times-Roman widths.

## The METS file

`mets.xml` wraps `ground_truth.xml` in METS (validated against METS 1.12.1),
so the page can also be read as METS/ALTO. Its logical structMap records the
page's stories, grouped by hand from the page image. Below the running head
the whole page is one feature, "Facts for Non-Spiritualists" (its intro says
it is reprinted over this and the next page), in five sections under smaller
headings: the intro; "Evidence that Spiritualism deserves investigation",
running from column 1 into column 3; "Mr. Home's affidavit"; "What is the use
of Spiritualism?"; and "How to form spirit circles", which runs on to p. 16.
It is one `ARTICLE` holding five `SECTION` divs, each listing its blocks in
reading order; the running head is in no article.

`read_mets` reads the feature as one article; `read_mets(...,
article_types="SECTION")` reads each section as one. Either way `tag_ssus`
gives the ALTO's 17 SSUs, as it splits at every column: the stories add which
SSUs belong together, which the ALTO does not record. It is written by
`scripts/make_spiritualist_mets.py`.

## The synthetic parse

`synthetic_boxes.csv` is a parse of the page made by hand to show every
MOTe failure, which the two real models make only faintly. Its boxes were
built from the ground truth's SSU extents, cut at the column gutters, and
then flawed on purpose:

- **Missing**: no box for the running head's date and page number, for two
  paragraphs of column 1, or for the foot of column 4.
- **Overlap**: part of column 1 detected twice.
- **Trespass**: one box across columns 2 and 3, joining two stories.
- **Overlap and Trespass**: a box across columns 3 and 4, over boxes
  already there.
- **Excess**: column 4's box runs into the right margin, and a box sits on
  the blank strip below the text.

`load_spiritualist_example().synthetic` gives it as `Predictions`. With
`mote`, it scores MOTe = 0.226 (Missing 0.078, Overlap 0.068, Trespass
0.081) and Excess 0.274.

## OCR of the regions

`tesseract_on_gt.json` and `tesseract_on_synthetic.json` give the CEV what
it needs to split OCR error from layout error: the same engine's text on
perfect layout (the ground-truth SSUs) and on predicted layout (the
synthetic boxes). Both were read from the full-resolution scan by
`scripts/make_spiritualist_ocr.py`, Tesseract 5.3.4 with `-l eng --psm 6`,
each crop given a 12-pixel white border. An SSU is read as one image, the
box around its blocks with everything outside them painted white: cropping
block by block reads their boundary lines twice (the blocks' boxes overlap
a little), and the plain box takes in slivers of the next column. The
column rules inside some blocks still read as `|`.

Use them with Tesseract's own output only: `d_ocr` compares one engine on
perfect and predicted layout, so it means nothing against Granite.
