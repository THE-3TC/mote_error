"""The low-level toolkit, for full control.

The top-level API (:func:`mote_error.mote`, :func:`mote_error.cpe`,
:func:`mote_error.cev`) takes converted ``GroundTruth`` / ``Predictions``
objects and handles coordinate frames and rasterisation for you. Everything
here works on raw arrays instead: SSU id maps and prediction masks for MOTe,
token Counters and ``RegionChars`` for the CEV and CPE. Use it when you need a
custom canvas, your own rasterisation, or dataset-level accumulation.

    from mote_error.core import mote, boxes_to_gt_ssu_map, boxes_to_pred_masks
"""

from mote_error.layout import (
    mote,
    missing,
    coverage,
    overlap,
    trespass,
    excess,
    iou,
    mean_iou,
    f1,
)
from mote_error.ocr import (
    shannon_entropy,
    jensen_shannon_divergence,
    text_to_counter,
    jsd_distance,
    spacer,
    spacer_micro,
    pool_spacer,
    assign_to_gt,
    cdd_decomp,
    spacer_decomp,
    cdd_decomp_spatial,
    spacer_decomp_spatial,
)
from mote_error.character import cpe, pool_cpe
from mote_error.class_metrics import (
    mote_class,
    coverage_matrix,
    overlap_matrix,
    trespass_matrix,
    class_confusion_counts,
    sum_class_counts,
    finalize_class_counts,
)
from mote_error.types import (
    MaskInstance,
    MOTeComponents,
    ClassMOTeResult,
    ClassMOTeCounts,
    TokenPositions,
    RegionChars,
    RegionPixels,
    GTBoxes,
    CDDDecomposition,
    SpACERDecomposition,
    SpACERUnit,
    CPECounts,
    CPEResult,
)
from mote_error.adapters import (
    compute_canvas,
    boxes_to_gt_ssu_map,
    boxes_to_pred_masks,
    boxes_to_region_pixels,
    polygons_to_panoptic_mask,
    hf_instance_seg_to_masks,
    hf_panoptic_seg_to_masks,
    build_ssu_to_class,
)
from mote_error.panoptic_quality import panoptic_quality
from mote_error.visualisation import (
    MIXED_KEY,
    class_palette,
    compute_class_masks,
    compute_mote_masks,
    visualize_class_masks,
    visualize_mote_states,
)
from mote_error.dataset import (
    load_limerick_example,
    extract_ssu_boxes,
    extract_line_boxes,
    extract_word_boxes,
    chars_to_region_chars,
    reconstruct_text,
)
from mote_error.alto_ssu_tagger import ALTOSSUTagger, assign_alto_ssu

__all__ = [
    # MOTe
    "mote", "missing", "coverage", "overlap", "trespass", "excess",
    "iou", "mean_iou", "f1",
    "mote_class", "coverage_matrix", "overlap_matrix", "trespass_matrix",
    "class_confusion_counts", "sum_class_counts", "finalize_class_counts",
    "panoptic_quality",
    # CEV
    "shannon_entropy", "jensen_shannon_divergence", "text_to_counter", "jsd_distance",
    "spacer", "spacer_micro", "pool_spacer", "assign_to_gt",
    "cdd_decomp", "spacer_decomp", "cdd_decomp_spatial", "spacer_decomp_spatial",
    # CPE
    "cpe", "pool_cpe",
    # Types
    "MaskInstance", "MOTeComponents", "ClassMOTeResult", "ClassMOTeCounts",
    "TokenPositions", "RegionChars", "RegionPixels", "GTBoxes",
    "CDDDecomposition", "SpACERDecomposition", "SpACERUnit", "CPECounts", "CPEResult",
    # Rasterisation and conversion
    "compute_canvas", "boxes_to_gt_ssu_map", "boxes_to_pred_masks", "boxes_to_region_pixels",
    "polygons_to_panoptic_mask", "hf_instance_seg_to_masks", "hf_panoptic_seg_to_masks",
    "build_ssu_to_class",
    # Visualisation
    "MIXED_KEY", "class_palette", "compute_class_masks", "compute_mote_masks",
    "visualize_class_masks", "visualize_mote_states",
    # Example data and helpers
    "load_limerick_example", "extract_ssu_boxes", "extract_line_boxes", "extract_word_boxes",
    "chars_to_region_chars", "reconstruct_text",
    "ALTOSSUTagger", "assign_alto_ssu",
]
