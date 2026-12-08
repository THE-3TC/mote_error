# Command line

The `mote-error` command scores whole folders of pages without any Python.
It installs with the library:

```bash
pip install mote_error
```

It has two commands:

| Command | What it needs | What it gives |
|---|---|---|
| `mote-error coverage PRED` | predictions only | each page's coverage and overlap |
| `mote-error mote GT PRED` | ground truth and predictions | each page's MOTe, Missing, Overlap, Trespass and Excess |

`GT` and `PRED` are each a folder or a single file.

## Try it on the bundled page

The library includes one real page: The Spiritualist, 3 December 1869,
p. 15. It comes with hand-corrected ground truth and with Granite Docling's
and Tesseract's parses. To try the commands, copy the files into three
folders:

```python
import shutil
from pathlib import Path
from mote_error import spiritualist_files

files = spiritualist_files()
for folder, name in [("ground_truth", "ground_truth.xml"),
                     ("granite", "granite_docling.dclg"),
                     ("tesseract", "tesseract.xml")]:
    Path(folder).mkdir(exist_ok=True)
    shutil.copy(files[name], Path(folder) / ("p15" + Path(name).suffix))
```

Score Tesseract's layout against the ground truth:

```bash
mote-error mote ground_truth tesseract
```

```text
file  page  mote  missing  overlap  trespass  excess  n_gt  n_pred
 p15     0 0.060    0.051    0.007     0.002   0.006    61      89

1 pages scored
        mote  missing  overlap  trespass  excess
mean   0.060    0.051    0.007     0.002   0.006
median 0.060    0.051    0.007     0.002   0.006
```

There is one row per page, then the mean and median over the pages. Each
page counts once, whatever its size. With a folder of hundreds of pages,
save the rows as a spreadsheet instead of printing them:

```bash
mote-error mote ground_truth tesseract --out scores.csv
```

## Check a digitisation run without ground truth

Most pages of a digitisation programme have no ground truth.
`coverage` reports how much of each page the parse covers, and how much of
it is covered twice:

```bash
mote-error coverage granite
```

```text
file  page  coverage  overlap  n_pred
 p15     0     0.722    0.001      65

1 pages scored
        coverage  overlap
mean       0.722    0.001
median     0.722    0.001
```

Coverage never reaches 1, because margins and gutters hold no text. Compare
it between pages of the same kind: a page covered much less than the others
has probably lost text. Overlap should be close to 0, so a page with
noticeable overlap is worth a look. Trespass and Excess need ground truth,
so `coverage` does not report them. See
[Recipes](examples/recipes.md#check-a-digitisation-run-without-ground-truth)
for an example.

## Formats

The command reads each file's format from the file itself. A folder can
mix formats, and the ground truth and predictions do not have to be in
the same format.

| Format | Recognised by | Pages per file |
|---|---|---|
| PAGE XML | its `<PcGts>` root | one |
| ALTO XML | its `<alto>` root | one or more |
| METS/ALTO | its `<mets>` root; the ALTO files it links are read through it, not again on their own | one per linked ALTO |
| DocLang | `.dclg` or `.dclx` | one or more |
| CSV | `.csv` | one, or one per `filename` |

Other files in a folder, such as the page images, are ignored.

Coordinates do not need to match. DocLang works on a grid rather than in
pixels, and a parse may be of a smaller scan than the ground truth. Each
side is scaled to its own recorded page size, so the two line up.

### Anything else: CSV

Any other tool's output, such as YOLO, a COCO file or your own model, goes
in as CSV. The CSV needs one row per region, with these columns:

| Column | Needed | Contents |
|---|---|---|
| `x`, `y`, `width`, `height` | yes | the region's box in pixels |
| `filename` | for several pages | the page the row belongs to, e.g. `p15.jpg` |
| `image_width`, `image_height` | if the ground truth is also CSV, or for `coverage` | the page size in pixels |
| `class`, `text`, `ssu_id` | no | as in [`TextRegions.from_dataframe`](reference/inputs.md) |
| `is_text` | no | `False` for images, figures and other non-text regions; without it every region is text |
| `is_table` | no | `True` for tables, whose `text` is the table as CSV |

A `polygon_points` column (`"x,y x,y ..."`) can replace the box. When
the predictions are CSV and the ground truth is not, the boxes are taken
to be in the ground truth's pixels unless `image_width` and
`image_height` say otherwise.

One CSV can hold a whole run. Each `filename` is paired with the
ground-truth file of the same name: rows for `p15.jpg` are scored against
`p15.xml`.

## How files are paired

Files are paired by name without the extension, so
`ground_truth/0015.xml` is scored against `predictions/0015.dclg`. Within
a pair, pages are matched in order, and the two files must have the same
number of pages. Two single files are always a pair, whatever their names:

```sh
mote-error mote issue_mets.xml tesseract_page.xml
```

A ground-truth file with no predictions file of the same name is listed as
not scored. A predictions file with no ground truth gets a warning.

## Where the SSUs come from: `--ssus`

MOTe needs the ground truth's SSUs (see
[Where SSUs come from](concepts.md#where-ssus-come-from)). `--ssus` says
where they come from:

| `--ssus` | SSUs |
|---|---|
| `file` (the default) | as recorded in the file. If the file records none, the page is not scored, and the message names the other two options. |
| `infer` | inferred from the file's classes and reading order (`tag_ssus`). This works for PAGE, ALTO with tags, METS and DocLang. METS articles and PAGE reading-order groups are kept apart. |
| `per-region` | each region is its own SSU |

On the bundled page, the stored SSUs and inferred ones give the same
score. One SSU per region counts paragraphs read across two ground-truth
blocks as Trespass:

```bash
mote-error mote ground_truth tesseract --ssus per-region
```

```text
file  page  mote  missing  overlap  trespass  excess  n_gt  n_pred
 p15     0 0.097    0.051    0.007     0.039   0.006    61      89

1 pages scored
        mote  missing  overlap  trespass  excess
mean   0.097    0.051    0.007     0.039   0.006
median 0.097    0.051    0.007     0.039   0.006
```

`--ssus` affects only the ground truth. Predictions are always one region
at a time.

## When a page cannot be scored

A file that cannot be read, such as malformed XML from a model, or a page
missing what the command needs, does not stop the run. It is listed under
the table with the reason:

```bash
mote-error mote tesseract granite
```

```text
file  page  mote  missing  overlap  trespass  excess  n_gt  n_pred
 p15     0                                              89      65

not scored: p15 page 0: the ground truth records no SSUs. Use --ssus infer to infer them from the file's classes, or --ssus per-region to make each region its own SSU

0 pages scored, 1 not scored
```

With `--out`, the reason goes in the CSV's `error` column. The command
exits with status 1 only when no page at all could be scored.

## Beyond the command

The command covers MOTe and coverage. CEV and CPE, per-class scores and
plots of where the errors are need the Python library. Start from
[Getting started](getting-started.md).
