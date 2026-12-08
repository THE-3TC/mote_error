# Class-level MOTe

MOTe scores the layout whatever the classes: a region found once, in its
own unit, scores perfectly even if the model calls a headline body text.
Class errors still matter downstream, for an index of headlines, say, or
for separating adverts from news. `mote(gt, preds, per_class=True)`
repeats MOTe's decomposition for each class and adds where each class's
predictions land.

Sections 1 and 2 use the limerick page from [Why MOTe, not F1?](why-mote.md),
which has two classes: each limerick's title is a **headline**, and its
lines are **text**. Class-level MOTe needs a class on every ground-truth
SSU and every prediction.

```python
import numpy as np
import pandas as pd
from mote_error import GroundTruth, Predictions, load_limerick_example, mote
from mote_error.dataset import extract_ssu_boxes

chars, image, detector = load_limerick_example()
h, w = image.shape[:2]
gt = GroundTruth.from_char_table(chars, image_size=(w, h))      # SSUs with their classes
ssus = extract_ssu_boxes(chars)
true_classes = [b["ssu_class"] for b in ssus]


def score(boxes, classes):
    xywh = np.array([[b["x"], b["y"], b["width"], b["height"]] for b in boxes])
    return mote(gt, Predictions.from_boxes(xywh, "xywh", labels=classes), per_class=True)


def per_class(c):
    """Each class's coverage precision, recall and F1, and its Missing."""
    return pd.DataFrame({"precision": c.coverage_precision, "recall": c.coverage_recall,
                         "F1 (Dice)": c.coverage_f1, "Missing": c.missing_rate},
                        index=c.classes).round(3)


def matrix(m, c):
    """A K×K matrix: rows are the predicted class, columns the ground-truth class."""
    return pd.DataFrame(m, index=[f"predicted {k}" for k in c.classes],
                        columns=[f"on {k}" for k in c.classes]).round(3)
```

## 1. The right boxes, the wrong classes

Every box is exactly right, but two labels are wrong: the first title is
called text, and the third limerick is called a headline.

![The ground truth's classes, and the predicted classes with two labels wrong](images/class_mote_wrong_labels.png)

```python
wrong = list(true_classes)
wrong[0], wrong[6] = "text", "headline"
result = score(ssus, wrong)
print(result)
print(per_class(result.per_class))
print(matrix(result.per_class.coverage_matrix, result.per_class))
```

```text
MOTe=0.000  (Missing=0.000  Overlap=0.000  Trespass=0.000)  Excess=0.000
          precision  recall  F1 (Dice)  Missing
headline       0.16   0.669      0.258      0.0
text           0.96   0.695      0.806      0.0
                    on headline  on text
predicted headline         0.16     0.84
predicted text             0.04     0.96
```

MOTe is 0: the layout is perfect. The class-level results find the two
errors.

**Coverage precision, recall and F1** compare each class's predicted area
with that class's ground truth, pixel by pixel. Precision is the share of
a class's predicted area that lies on its own class; recall is the share of
the class's ground truth that its predictions cover. Their F1 is the
**Dice** score of the class's predicted and true areas. Unlike the box F1
of [Why MOTe, not F1?](why-mote.md), it needs no matching of boxes and no
IoU threshold. Headlines score badly: most of what the model calls a
headline is the third limerick, so their precision is 0.16, and the first
title is not called a headline, so their recall is 0.67. Text keeps its
precision, 0.96, as the title it wrongly takes in is small, but its recall
falls to 0.70, as the third limerick is not called text.
`micro_f1` pools every class into one score.

The **coverage confusion matrix** says where each class's predicted area
lands. Each row is a predicted class and sums to 1. A perfect model has
1 on the diagonal. Here 84% of the area predicted as headline is text:
the headline row shows the third limerick, called a headline. The text
row's 4% on headlines is the first title, called text.

## 2. Class errors and layout errors together

Real models get both wrong. Here is the detector from
[Why MOTe, not F1?](why-mote.md#3-f1-cannot-say-what-went-wrong), with a
class on each box. Each box takes the class of what it was aimed at,
except one: the small second box on the first limerick, which duplicates
part of its text, is called a headline.

![The detector's predicted classes; pixels claimed by both classes are mixed](images/class_mote_detector.png)

```python
detector_classes = ["text", "headline", "headline", "text", "headline", "text"]
result = score(detector, detector_classes)
c = result.per_class
print(result)
print(per_class(c))
print(matrix(c.coverage_matrix, c))
```

```text
MOTe=0.330  (Missing=0.087  Overlap=0.122  Trespass=0.122)  Excess=0.073
          precision  recall  F1 (Dice)  Missing
headline      0.414   0.669      0.511    0.331
text          0.938   0.934      0.936    0.066
                    on headline  on text
predicted headline        0.456    0.544
predicted text            0.012    0.988
```

MOTe is 0.33 as before: the class error changes nothing in the layout.
The headline's precision falls to 0.41, as more than half the area called
headline is text. A third of the headline area is Missing: the first
title, which no box found.

The **overlap** and **trespass confusion matrices** say which classes the
two layout errors involve:

```python
print(matrix(c.overlap_matrix, c))
print(matrix(c.trespass_matrix, c))
```

```text
                    on headline  on text
predicted headline        0.144    0.856
predicted text            0.063    0.937
                    on headline  on text
predicted headline        0.000    0.000
predicted text            0.088    0.912
```

The overlap matrix's rows take the ground truth that a class's predictions
share with another prediction, and say which class that ground truth is.
The headline row puts 86% of it on text: the box called a headline
duplicates part of a limerick. The text row is mostly on text: the text boxes are doubled over the
limericks, by the box called a headline and by each other.

The trespass matrix's rows take the ground truth a class's predictions
cover in a unit other than their own. Its diagonal is trespass on other
units of the same class. The text row puts 91% of the text boxes' trespass
on other text: the box that runs across both columns reads the end of the
second limerick and the start of the third as one. The rest, 9%, is on a
headline: that box also takes in the third limerick's title. The headline
row is empty, as no headline box crosses into another unit.

The **shares** say how much of the page's Overlap and Trespass each class
of prediction is responsible for, and how the Missing area splits between
the ground-truth classes:

```python
print(pd.DataFrame({"Overlap share": c.overlap_share, "Trespass share": c.trespass_share,
                    "Missing share": c.missing_share}, index=c.classes).round(3))
```

```text
          Overlap share  Trespass share  Missing share
headline          0.306             0.0          0.303
text              0.694             1.0          0.697
```

Nearly a third of the Overlap comes from the one box called a headline; all the
Trespass comes from text boxes; and of the area no box found, 30% is
headline, though headlines are only 8% of the ground truth.

## 3. Real life example

While the limerick page is built to show each error clearly. It can be helpful to see how it looks with a real model and real document. We can use page 15 of *The Spiritualist* (3 December 1869), bundled with mote_error, parsed by IBM's Granite Docling V2 2B with its own classes. The ground truth has four classes: the **page_header** (date,
title and page number), five **heading**s, one numbered **list**, and **text** for the rest, which is 98% of the area.

![Granite Docling's predicted classes](images/class_mote_spiritualist_granite.jpg)

```python
from mote_error import load_spiritualist_example

example = load_spiritualist_example()
page_gt = example.regions.to_ground_truth()                    # with the regions' classes
granite = example.predictions["granite_docling"].to_predictions()
result = mote(page_gt, granite, per_class=True)
c = result.per_class
print(result)
print(per_class(c))
print(matrix(c.coverage_matrix, c))
```

```text
MOTe=0.034  (Missing=0.031  Overlap=0.002  Trespass=0.002)  Excess=0.017
             precision  recall  F1 (Dice)  Missing
heading          0.928   0.706      0.802    0.174
list             0.000   0.000      0.000    0.268
page_header      0.979   0.706      0.821    0.294
text             0.987   0.974      0.981    0.026
                       on heading  on list  on page_header  on text
predicted heading           1.000    0.000             0.0    0.000
predicted list              0.000    0.000             0.0    0.000
predicted page_header       0.000    0.000             1.0    0.000
predicted text              0.001    0.006             0.0    0.993
```

The layout is good: MOTe 0.034. The classes show three things the layout
score cannot:

- **The list is called text.** Granite boxes each item of the numbered list
  as its own text line, so nothing is predicted a list: the list's
  precision, recall and F1 are 0. The text row's 0.6% on the list is
  those items.
- **One heading is called text.** "How to form spirit circles", the last
  heading, is boxed but called text. With the Missing below, heading recall
  falls to 0.71, while heading precision stays high: what Granite calls a
  heading is a heading.
- **The small classes go partly unfound.** Granite's box for "Mr. Home's
  affidavit" covers under half of it, so 17% of the heading area is
  Missing. Its boxes around the page header and the list's items are
  tight, missing 29% and 27% of them. Only 3% of the text is Missing.

The **overlap** and **trespass confusion matrices** say which classes the
page's small layout errors involve:

```python
print(matrix(c.overlap_matrix, c))
print(matrix(c.trespass_matrix, c))
```

```text
                       on heading  on list  on page_header  on text
predicted heading             0.0    0.000             0.0    0.000
predicted list                0.0    0.000             0.0    0.000
predicted page_header         0.0    0.000             0.0    0.000
predicted text                0.0    0.361             0.0    0.639
                       on heading  on list  on page_header  on text
predicted heading           0.000      0.0             0.0    0.000
predicted list              0.000      0.0             0.0    0.000
predicted page_header       0.000      0.0             0.0    0.000
predicted text              0.121      0.0             0.0    0.879
```

All the Overlap comes from text boxes, and over a third of it lies on the
list: the boxes of its items overlap each other. All the Trespass comes
from text boxes too, and 12% of it is on a heading: the paragraph box under
"Facts for non-Spiritualists" reaches up into the heading.

The **shares** say how much of the page's Overlap and Trespass each class
of prediction is responsible for, and how the Missing area splits between
the ground-truth classes:

```python
print(pd.DataFrame({"Overlap share": c.overlap_share, "Trespass share": c.trespass_share,
                    "Missing share": c.missing_share}, index=c.classes).round(3))
```

```text
             Overlap share  Trespass share  Missing share
heading                0.0             0.0          0.058
list                   0.0             0.0          0.064
page_header            0.0             0.0          0.055
text                   1.0             1.0          0.823
```

The headings, list and page header are each about 6% of the Missing area,
though each is 1% of the ground truth or less: Granite finds the small
classes less fully than the text. On a page this size, a class error on
one small region is a small share of a large class, so read the rows of
the rare classes, not the large ones.

## What to look at

| Question | Where |
|---|---|
| Is the layout right, whatever the classes? | `result.mote` and its parts |
| How well is each class found? | `coverage_precision`, `coverage_recall`, `coverage_f1` (Dice) |
| Which classes are mistaken for which? | `coverage_matrix` |
| Which classes are read twice, and over what? | `overlap_matrix`, `overlap_share` |
| Which classes run into other units, and whose? | `trespass_matrix`, `trespass_share` |
| Which classes go unfound? | `missing_rate`, `missing_share` |

All are on `result.per_class`; see
[`ClassMOTeResult`](reference/metrics.md#mote_error.types.ClassMOTeResult) for their exact definitions.
