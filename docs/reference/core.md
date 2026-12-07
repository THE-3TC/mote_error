# Low-level toolkit

The top-level functions (`mote`, `cpe`, `cev`, `page_coverage`) take
`GroundTruth`, `GroundTruthChars` and `Predictions` objects, and handle
coordinate frames and rasterising for you. Use them unless you need more
control.

`mote_error.core` has the array-level functions behind them. They work on raw
inputs: SSU id maps and prediction masks for MOTe, character counters and
per-region characters for the CEV and CPE. Use them for a custom canvas,
your own rasterising, or pooling counts over a dataset.

```py
from mote_error.core import mote, boxes_to_gt_ssu_map, boxes_to_pred_masks, compute_canvas
```

!!! note "Stability"
    The top-level API is the stable one. `mote_error.core` is public, but its
    functions may change in a minor release. Any change will be listed in the
    changelog.

| Area | Functions |
|---|---|
| MOTe | `mote(gt_ssu_map, masks)` or `mote(GTBoxes, boxes)`, with `weight_missing`, `weight_overlap`, `weight_trespass`; `missing`, `coverage`, `overlap`, `trespass`, `excess`, `mote_class` |
| CEV | `spacer`, `spacer_micro`, `pool_spacer`, `spacer_decomp`, `cdd_decomp`, `spacer_decomp_spatial`, `cdd_decomp_spatial`, `assign_to_gt`, `jsd_distance`, `text_to_counter` |
| CPE | `cpe(RegionChars, regions)`, `pool_cpe` |
| Rasterising | `compute_canvas`, `boxes_to_gt_ssu_map`, `boxes_to_pred_masks`, `boxes_to_region_pixels` |
| Visualisation | `compute_mote_masks`, `visualize_mote_states`, `compute_class_masks`, `visualize_class_masks` |
| Baselines | `iou`, `mean_iou`, `f1`: the instance-matching metrics MOTe is compared with in the paper |

## MOTe

::: mote_error.core.mote
::: mote_error.core.GTBoxes
::: mote_error.core.mote_class

## CEV

::: mote_error.core.spacer_decomp
::: mote_error.core.cdd_decomp
::: mote_error.core.spacer_decomp_spatial
::: mote_error.core.cdd_decomp_spatial
::: mote_error.core.pool_spacer

## CPE

::: mote_error.core.cpe
::: mote_error.core.pool_cpe

## Rasterising

::: mote_error.core.compute_canvas
::: mote_error.core.boxes_to_gt_ssu_map
::: mote_error.core.boxes_to_pred_masks

## Baselines

::: mote_error.core.f1
::: mote_error.core.mean_iou
