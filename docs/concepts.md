# Concepts

A document pipeline has two stages: **parsing** finds the regions of text
on the page, and **OCR** reads them. mote_error's measures each look at a
different part of that pipeline.

## The measures

| Measure | What it isolates | What you need |
|---|---|---|
| **MOTe** | Layout, by area: Missing, Overlap, Trespass (and Excess) | Ground-truth regions grouped into SSUs; predicted regions |
| **CPE** | Layout error counted in characters: each ground-truth character missed, read twice, or put in the wrong SSU (OCR error is not measured) | Each ground-truth character's position; predicted regions |
| **CEV** | The page's character error, split between parsing and OCR | Ground-truth text; OCR of the predicted regions (and of the ground-truth regions, to split it) |

MOTe and CPE measure the layout alone: they need no OCR. The CEV measures
the text that comes out of the whole pipeline, and its components say how
much of the error is due to each stage.

## The Character Error Vector

The CEV compares four bags of characters, one for each combination of
ground-truth or predicted parsing, and ground-truth or predicted text.
Because they are bags, reading order never matters.

```mermaid
flowchart LR
    GT["<b>Ground truth</b><br/>GT parse, GT text"]
    PARS["<b>Parsing only</b><br/>predicted parse, GT text"]
    OCR["<b>OCR only</b><br/>GT parse, OCR text"]
    TOTAL["<b>Pipeline output</b><br/>predicted parse, OCR text"]
    GT -- "d_pars" --> PARS
    GT -- "d_ocr" --> OCR
    PARS -- "d_int" --> TOTAL
    GT -- "d_total" --> TOTAL
```

- **`d_pars`**: what the layout alone does to the text, if the OCR were
  perfect. Characters no region covers are lost; characters two regions
  cover are counted twice.
- **`d_ocr`**: what the OCR alone does, reading the ground-truth regions.
- **`d_int`**: the interaction, from the parsing-only text to the final
  output: the OCR's errors on the predicted regions, which can be worse
  than on the true ones (a region across two columns reads them line by
  line, mixing them).
- **`d_total`**: the whole pipeline.

Which components you get depends on your ground truth:

| You have | You get |
|---|---|
| Ground-truth text, and OCR of the predicted regions | `d_total` |
| ... and OCR of the ground-truth regions | `d_ocr` too |
| Character positions, and OCR of both | All four, since the character positions give the parsing-only bag |

`d_ocr` and `d_total` only make sense with the same OCR engine on both:
they compare one engine's output on true and on predicted layout.

The CEV comes in two forms, computed together:

- **SpACER**, a count of character errors, like CER (`result.spacer`). Its
  **macro** score treats the page as one bag; its **micro** score works
  region by region and pools the counts, which needs the OCR of each
  ground-truth region.
- **CDD**, a distance between character distributions, built on the
  Jensen–Shannon distance (`result.cdd`).

## SSUs

A **structural semantic unit** (SSU) is a stretch of the page that belongs
together and should be read as one: a paragraph, a heading, a column of an
article. MOTe's Trespass is a region crossing from one SSU into another,
and the CEV's micro score is computed per SSU.

## Where SSUs come from

Few files record SSUs, but you rarely need to make them by hand:

| Route | When | How |
|---|---|---|
| **From the file** | Files written by mote_error's writers, which store each region's SSU | `regions.to_ground_truth()` |
| **Inferred** | PAGE, ALTO and DocLang files that record each region's class (heading, paragraph, ...): most do | `regions.to_ground_truth(tag_ssus(regions))` |
| **One per region** | No classes, or you want no grouping | `regions.to_ground_truth("per_region")` |

`tag_ssus` joins a region to the one before it in reading order when both
have the same class and it sits directly below. It never joins across the
groups a file records: PAGE reading-order groups, METS articles, DocLang
groups. It never guesses a class: a file with none gets an error, not a
guess.

The choice matters. With one SSU per region, a box that covers two
paragraphs of the same article counts as Trespass, which is rarely what
you want. See [Recipes](examples/recipes.md#where-the-ssus-come-from) for
the same page scored all three ways.
