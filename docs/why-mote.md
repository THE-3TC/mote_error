# Why MOTe, not F1?

Layout analysis is usually scored with F1: each predicted box is matched to
at most one ground-truth box, a match counts when the two overlap by at
least half (IoU ≥ 0.5), and F1 balances the matches against the misses
and extras. That suits object detection, where each object is one box.
It does not suit documents, where what matters is whether each piece of
text is found, found once, and kept with the text it belongs to, ready for
OCR.

F1 fails at this in four ways that matter for document layout analysis.
To show it, this page measures the actual harm to the text with the
**CPE** (Character Parsing Error): the share of the page's characters a
layout loses, reads more than once or mixes into another unit, assuming perfect OCR. The CPE needs every character's position, which most ground truth does not have, so it cannot be the everyday metric. It is the yardstick here: MOTe, which needs only regions, follows it; F1 does not.

All numbers on the page are generated from the code shown, run on the limerick page bundled with mote_error: three limericks in two columns, the second running across the column break.

```python
import numpy as np
from mote_error import GroundTruth, GroundTruthChars, Predictions, cpe, load_limerick_example, mote
from mote_error.dataset import extract_line_boxes, extract_ssu_boxes, extract_word_boxes
from mote_error.layout import f1

chars, image, detector = load_limerick_example()        # one row per character
h, w = image.shape[:2]
gt = GroundTruth.from_char_table(chars, image_size=(w, h))
gt_chars = GroundTruthChars.from_char_table(chars, image_size=(w, h))
ssus = extract_ssu_boxes(chars)                         # the ground truth's boxes, one per SSU


def xywh(boxes):
    return np.array([[b["x"], b["y"], b["width"], b["height"]] for b in boxes])


def compare(name, boxes, truth=gt, truth_boxes=ssus):
    preds = Predictions.from_boxes(xywh(boxes), "xywh")
    m, c = mote(truth, preds), cpe(gt_chars, preds)
    print(f"{name:<22} 1-F1 {1 - f1(boxes, truth_boxes):.2f} | MOTe {m.mote:.3f} = M {m.missing:.3f} "
          f"+ O {m.overlap:.3f} + T {m.trespass:.3f} | CPE {c.cpe:.3f}")
```

MOTe and the CPE are errors, 0 for a perfect layout, while F1 is 1 for a
perfect layout. So that all three read the same way, F1 is shown as its
error, 1 − F1: 0 when F1 calls the layout perfect, 1 when it finds
nothing right. The ground truth has
seven structural semantic units (SSUs): each title, and each limerick's
text, with the limerick that crosses the column break in two parts.

## 1. F1 punishes correct boxes at another granularity

The same text can be boxed by paragraph, by line or by word, none of
these are wrong, it is just an annotation or modelling choice.

![The limerick page boxed as SSUs, lines and words](images/limerick_granularity.png)

F1 needs one box per ground-truth box, so correct boxes at another
granularity fail to match, in either direction. Here are finer boxes
scored against the SSUs, then the SSUs scored against line-level ground
truth (each line labelled with its SSU):

```python
lines = extract_line_boxes(chars)
compare("SSUs (perfect)", ssus)
compare("lines", lines)
compare("words", extract_word_boxes(chars))

line_gt = GroundTruth.from_boxes(xywh(lines), "xywh", image_size=(w, h),
                                 ssu_ids=[int(b["ssu_id"]) for b in lines])
compare("SSUs, against lines", ssus, truth=line_gt, truth_boxes=lines)
```

```text
SSUs (perfect)         1-F1 0.00 | MOTe 0.000 = M 0.000 + O 0.000 + T 0.000 | CPE 0.000
lines                  1-F1 0.68 | MOTe 0.151 = M 0.151 + O 0.000 + T 0.000 | CPE 0.000
words                  1-F1 0.94 | MOTe 0.226 = M 0.226 + O 0.000 + T 0.000 | CPE 0.000
SSUs, against lines    1-F1 0.68 | MOTe 0.000 = M 0.000 + O 0.000 + T 0.000 | CPE 0.000
```

No parsing induced character errors are created in any of these: the CPE is 0. F1's error is high both ways: 0.68 for perfect lines, 0.94 for perfect words, and 0.68 again for perfect SSUs against line-level ground truth. MOTe is not affected at all when the predictions are coarser than the ground truth. When they are finer, MOTe overstates the harm, but by far less than F1: 0.15 and 0.23. Its Missing is the space between lines and words, which the SSU boxes include and the finer boxes do not; no character lies in it. Its Overlap and Trespass stay 0, because no text is read twice or mixed with another unit.

The SSU is designed to resolve this. MOTe scores predictions against semantically meaningful units of text, not against the annotator's boxes, so many predictions can make up one SSU, and one prediction can cover a whole SSU made of many boxes. The ground truth only needs each region's SSU. Files written by mote_error record them, and for PAGE, ALTO, METS and DocLang files, `tag_ssus` infers them from the classes and reading order most files record: see [Where SSUs come from](concepts.md#where-ssus-come-from).

## 2. F1 scores harmless and harmful errors the same

The below example shows different ways that the limerick text can be parsed. Missed regions, split paragraphs (granularity from earlier), or overlapping predictions. Finally merging a title with its text.

![Three errors on the first limerick that F1 scores alike](images/limerick_same_f1.png)

```python
def box(x, y, width, height):
    return {"x": x, "y": y, "width": width, "height": height}


title, poem = ssus[0], ssus[1]                          # the first limerick's title and text
top = box(poem["x"], poem["y"], poem["width"], poem["height"] / 2)
bottom = box(poem["x"], poem["y"] + poem["height"] / 2, poem["width"], poem["height"] / 2)
merged = box(poem["x"], title["y"], poem["width"], poem["y"] + poem["height"] - title["y"])

compare("text missed", [title] + ssus[2:])
compare("text found twice", ssus + [poem])
compare("text split in two", [title, top, bottom] + ssus[2:])
compare("title merged with text", [merged] + ssus[2:])
```

```text
text missed            1-F1 0.08 | MOTe 0.329 = M 0.329 + O 0.000 + T 0.000 | CPE 0.299
text found twice       1-F1 0.07 | MOTe 0.329 = M 0.000 + O 0.329 + T 0.000 | CPE 0.299
text split in two      1-F1 0.07 | MOTe 0.000 = M 0.000 + O 0.000 + T 0.000 | CPE 0.000
title merged with text 1-F1 0.08 | MOTe 0.027 = M 0.000 + O 0.000 + T 0.027 | CPE 0.033
```

F1's error is about 0.07 for all four. The harm is nothing alike. Missing the poem
loses 30% of the page's characters, and finding it twice repeats them:
F1 calls either a near-perfect layout. MOTe gives 0.33 for each and names
the error, Missing or Overlap, as the CPE does. Splitting the poem loses
nothing, as its halves are read in order, and MOTe and the CPE are 0.
Merging a title with its text mixes two units, but only by the title's
characters, so MOTe and the CPE are both about 0.03.

## 3. F1 cannot say what went wrong

Typically real errors involved mixed types. Here is a detector's output on the page, with each pixel coloured by its MOTe state:

![MOTe pixel states for the detector's boxes](example_mote_components.png)

```python
compare("detector", detector)
print(cpe(gt_chars, Predictions.from_boxes(xywh(detector), "xywh")))
```

```text
detector               1-F1 0.23 | MOTe 0.330 = M 0.087 + O 0.122 + T 0.122 | CPE 0.292
CPE=0.292  (Missing=0.096  Overlap=0.075  Trespass=0.073  Overlap+Trespass=0.047)  of 425 characters
```

F1's error of 0.23 (an F1 of 0.77) looks respectable. All F1 can add is its precision and
recall: how many boxes matched. A box that misses half a title and a box
that merges two poems are both just unmatched. MOTe splits its 0.33 into
the failures that each harm the text in their own way, as the CPE's
characters confirm:

- **Missing** (grey): a title and the end of a poem are not found, so
  their text is lost.
- **Overlap** (yellow): part of the first poem is in two boxes, so its
  text is read twice.
- **Trespass** (red, and purple with Overlap): one box runs across both
  columns, so a poem's end, the next title and the next poem's start are
  read as one, mixing two texts.
- **Excess** (blue, reported alongside): boxes spill onto the background.

## 4. F1 jumps at its threshold

A match needs an IoU of at least 0.5, so F1 changes all at once when the
boxes cross it, and not at all otherwise:

```python
def resize(b, by):
    """Grow (by > 0) or shrink (by < 0) a box about its centre, by a share of its size."""
    dx, dy = b["width"] * by / 2, b["height"] * by / 2
    return box(b["x"] - dx, b["y"] - dy, b["width"] + 2 * dx, b["height"] + 2 * dy)


for by in (-0.28, -0.30, 0.30):
    compare(f"every box {by:+.0%}", [resize(b, by) for b in ssus])
```

```text
every box -28%         1-F1 0.00 | MOTe 0.482 = M 0.482 + O 0.000 + T 0.000 | CPE 0.445
every box -30%         1-F1 1.00 | MOTe 0.510 = M 0.510 + O 0.000 + T 0.000 | CPE 0.461
every box +30%         1-F1 0.00 | MOTe 0.233 = M 0.000 + O 0.117 + T 0.117 | CPE 0.066
```

Boxes shrunk by 28% lose 45% of the characters, and F1 calls them perfect.
Two points more and F1's error is 1, though under 2% more of the characters are lost.
MOTe moves with the CPE: 0.48 and 0.51. Boxes 30% too big run into their
neighbours, and F1 again calls them perfect. They cover 11.7% of the
ground truth twice, once by its own unit's box and once by a neighbour's,
so each of those pixels is both Overlap and Trespass, and MOTe counts it
in both: 0.117 + 0.117. The CPE files such a character once, as
Overlap+Trespass, and counts a character only when its centre is
covered: 7% of them. The boxes clip the edges of their neighbours, so
18% of the characters are partly covered, and MOTe's 11.7% of the area
lies between the two.

## In short

Below is a direct comparison summarising the above. We are still using 1-F1, so this means for all three metric 0 is a perfect layout, and 1 means complete failure. Ideally 1-F1 and MOTe will be close to the CPE score which measures the actual harm caused by parsing induced error in terms of characters.

| What happens | 1 − F1 | MOTe | CPE (characters harmed) |
|---|---|---|---|
| Correct boxes, finer than the ground truth | 0.68 (lines), 0.94 (words) | 0.15, 0.23: the space between them | 0 |
| Correct boxes, coarser than the ground truth | 0.68 | 0 | 0 |
| Text missed, or found twice | 0.08, 0.07 | 0.33: Missing, Overlap | 0.30: Missing, Overlap |
| Text split in two | 0.07 | 0 | 0 |
| A detector's mixed errors | 0.23, and no more | 0.33: Missing, Overlap and Trespass | 0.29: the same three |
| Boxes shrunk by 28%, then 30% | 0, then 1 | 0.48, then 0.51 | 0.45, then 0.46 |

MOTe asks the question document layout analysis, which is primarily a precoruse to text extraction, needs to answer which is: is each
piece of text found, found once, and kept with its own unit? See
[Concepts](concepts.md) for how its errors are defined.
