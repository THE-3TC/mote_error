"""Adaptation utilities for bridging box-based data to mask-first MOTe evaluation.

This module centralizes common utilities used across runners, scripts, and tests:
- evaluation canvas sizing
- box rasterization into SSU-id maps and prediction masks
- box geometry helpers
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import math

import numpy as np
from PIL import Image, ImageDraw

from mote_error.types import Label, MaskInstance, RegionPixels


BBox = Dict[str, Any]



def pixel_edge(v: float) -> int:
    """The pixel index where a box edge at ``v`` falls under the pixel-centre rule.

    Pixel ``i`` lies inside ``[a, b)`` when its centre ``i + 0.5`` does, so it
    spans indices ``pixel_edge(a)`` to ``pixel_edge(b) - 1``. Polygons are
    filled by the same rule, so a rectangle gives the same pixels either way.
    """
    return int(math.ceil(v - 0.5))

def compute_canvas(src_w: int, src_h: int, max_dim: int = 2000) -> Tuple[int, int]:
    """Compute an evaluation canvas size by scaling the longest side to ``max_dim``.

    Use this when you want per-image canvas sizing that is capped to avoid
    creating excessively large pixel maps.  For a fixed canvas shared across
    many images (e.g. an entire dataset), simply pass the desired dimensions
    directly to :func:`boxes_to_gt_ssu_map` and :func:`boxes_to_pred_masks`
    without calling this helper.

    If the image already fits within ``max_dim`` on its longest side, the
    source dimensions are returned unchanged.

    Args:
        src_w: Source image width in pixels.
        src_h: Source image height in pixels.
        max_dim: Maximum allowed size for the longest dimension (default 2000).

    Returns:
        A tuple ``(canvas_w, canvas_h)`` — the canvas dimensions to use,
        aspect-ratio preserved and capped at ``max_dim`` on the longest side
        (minimum 1 on each side).

    Raises:
        ValueError: If ``src_w`` or ``src_h`` is not positive.
    """
    if src_w <= 0 or src_h <= 0:
        raise ValueError("Invalid image size")
    scale = min(1.0, float(max_dim) / float(max(src_w, src_h)))
    canvas_w = max(1, int(round(src_w * scale)))
    canvas_h = max(1, int(round(src_h * scale)))
    return canvas_w, canvas_h


def scale_box_xywh(
    box: BBox, scale_x: float, scale_y: float
) -> Tuple[int, int, int, int]:
    """Scale an XYWH bounding box and convert it to integer XYXY coordinates.

    Args:
        box: Bounding box dict with keys ``"x"``, ``"y"``, ``"width"``, and
            ``"height"`` in XYWH format.
        scale_x: Multiplicative scale factor to apply to x coordinates.
        scale_y: Multiplicative scale factor to apply to y coordinates.

    Returns:
        A tuple ``(x1, y1, x2, y2)`` of rounded integer pixel coordinates in
        XYXY format.
    """
    x1 = pixel_edge(float(box["x"]) * scale_x)
    y1 = pixel_edge(float(box["y"]) * scale_y)
    x2 = pixel_edge((float(box["x"]) + float(box["width"])) * scale_x)
    y2 = pixel_edge((float(box["y"]) + float(box["height"])) * scale_y)
    return x1, y1, x2, y2


def clamp_box(x1: int, y1: int, x2: int, y2: int, w: int, h: int) -> Tuple[int, int, int, int]:
    """Clamp XYXY bounding box coordinates to the image boundary.

    Args:
        x1: Left edge of the box.
        y1: Top edge of the box.
        x2: Right edge of the box.
        y2: Bottom edge of the box.
        w: Image width; x coordinates are clamped to ``[0, w]``.
        h: Image height; y coordinates are clamped to ``[0, h]``.

    Returns:
        A tuple ``(x1, y1, x2, y2)`` with all values clamped within the image.
    """
    x1c = max(0, min(w, x1))
    x2c = max(0, min(w, x2))
    y1c = max(0, min(h, y1))
    y2c = max(0, min(h, y2))
    return x1c, y1c, x2c, y2c


def boxes_to_gt_ssu_map(
    boxes: Sequence[BBox],
    src_w: int,
    src_h: int,
    canvas_w: int,
    canvas_h: int,
    *,
    ssu_id_key: str = "ssu_id",
) -> np.ndarray:
    """Rasterize ground-truth SSU boxes onto a 2D SSU id map.

    Each box is scaled from the source coordinate space ``(src_w, src_h)``
    onto the output canvas ``(canvas_w, canvas_h)``, clamped, and painted with
    its integer SSU id.  A first-write-wins policy is used to handle small
    boundary overlaps that can arise from rounding in real-world annotations:
    once a pixel has been assigned a non-zero SSU id it will not be overwritten.

    The source and canvas dimensions may differ — for example when GT
    annotations were made at a lower resolution than the prediction image, or
    when a fixed canvas size is shared across a dataset.  Pass the same
    ``(canvas_w, canvas_h)`` to :func:`boxes_to_pred_masks` so that both maps
    are on the same coordinate grid.

    To compute a per-image canvas capped at a maximum dimension, use
    :func:`compute_canvas` to obtain ``(canvas_w, canvas_h)`` first.

    Args:
        boxes: Sequence of ground-truth annotation boxes in XYWH format, each
            containing at minimum the ``ssu_id_key`` field.
        src_w: Width of the coordinate space the boxes are defined in.
        src_h: Height of the coordinate space the boxes are defined in.
        canvas_w: Width of the output map in pixels.
        canvas_h: Height of the output map in pixels.
        ssu_id_key: Key in each box dict that holds the integer SSU id
            (default ``"ssu_id"``).

    Returns:
        A 2D ``int32`` array of shape ``(canvas_h, canvas_w)`` where each pixel
        holds the SSU id of the ground-truth region it belongs to
        (0 = background).
    """
    scale_x = canvas_w / src_w
    scale_y = canvas_h / src_h
    gt_map = np.zeros((canvas_h, canvas_w), dtype=np.int32)
    for g in boxes:
        ssu_id = int(g[ssu_id_key])
        x1, y1, x2, y2 = scale_box_xywh(g, scale_x, scale_y)
        x1, y1, x2, y2 = clamp_box(x1, y1, x2, y2, canvas_w, canvas_h)
        if x2 <= x1 or y2 <= y1:
            continue
        roi = gt_map[y1:y2, x1:x2]
        roi[roi == 0] = ssu_id
    return gt_map


def boxes_to_pred_masks(
    boxes: Sequence[BBox],
    src_w: int,
    src_h: int,
    canvas_w: int,
    canvas_h: int,
) -> List[MaskInstance]:
    """Rasterize a list of prediction bounding boxes into :class:`MaskInstance` objects.

    Each box is scaled from the source coordinate space ``(src_w, src_h)``
    onto the output canvas ``(canvas_w, canvas_h)``, clamped, and painted as
    ``True`` on its own boolean canvas.  Boxes that collapse to zero area after
    clamping produce an all-``False`` mask.

    The source and canvas dimensions may differ — for example when predictions
    were made at a higher resolution than the GT annotations, or when a fixed
    canvas size is shared across a dataset.  Pass the same
    ``(canvas_w, canvas_h)`` used for :func:`boxes_to_gt_ssu_map` so that both
    maps are on the same coordinate grid.

    To compute a per-image canvas capped at a maximum dimension, use
    :func:`compute_canvas` to obtain ``(canvas_w, canvas_h)`` first.

    Args:
        boxes: Sequence of prediction bounding boxes in XYWH format.  Each box
            may optionally contain a ``"class"``, ``"label"``, or ``"class_name"``
            key; if absent the label defaults to ``"unknown"``.
        src_w: Width of the coordinate space the boxes are defined in.
        src_h: Height of the coordinate space the boxes are defined in.
        canvas_w: Canvas width in pixels.
        canvas_h: Canvas height in pixels.

    Returns:
        List of :class:`~mote_error.types.MaskInstance` objects, one per input
        box, with ``mask`` set to the 2D boolean array and ``label`` extracted
        from the box dict.
    """
    scale_x = canvas_w / src_w
    scale_y = canvas_h / src_h
    instances: List[MaskInstance] = []
    for idx, p in enumerate(boxes):
        m = np.zeros((canvas_h, canvas_w), dtype=bool)
        x1, y1, x2, y2 = scale_box_xywh(p, scale_x, scale_y)
        x1, y1, x2, y2 = clamp_box(x1, y1, x2, y2, canvas_w, canvas_h)
        if x2 > x1 and y2 > y1:
            m[y1:y2, x1:x2] = True
        # Extract label from common box-dict keys
        label: Label = "unknown"
        for key in ("class", "label", "class_name", "category"):
            if key in p:
                label = p[key]
                break
        instances.append(MaskInstance(mask=m, label=label, pred_id=idx))
    return instances


def boxes_to_region_pixels(
    boxes: Sequence[BBox],
    *,
    scale: float = 1.0,
    region_id_key: Optional[str] = None,
) -> RegionPixels:
    """Convert bounding boxes to a flat pixel-membership table.

    Each pixel inside each box is emitted as a ``(region_id, x, y)`` entry.
    Overlapping boxes produce duplicate ``(x, y)`` pairs with different
    ``region_ids``, preserving overlap information for R construction.

    Args:
        boxes: Sequence of bounding box dicts in XYWH format.
        scale: Scale factor applied to each box before rasterization.
        region_id_key: Optional key in each box dict whose value is used as
            the region id. When ``None`` (default), the 0-based index of the
            box in ``boxes`` is used.

    Returns:
        :class:`RegionPixels` with one entry per pixel in each box.
        Returns an empty ``RegionPixels`` if ``boxes`` is empty or all boxes
        have zero area after scaling.
    """
    all_rids: List[int] = []
    all_xs: List[int] = []
    all_ys: List[int] = []

    for idx, box in enumerate(boxes):
        rid = int(box[region_id_key]) if region_id_key is not None else idx
        x1 = pixel_edge(float(box["x"]) * scale)
        y1 = pixel_edge(float(box["y"]) * scale)
        x2 = pixel_edge((float(box["x"]) + float(box["width"])) * scale)
        y2 = pixel_edge((float(box["y"]) + float(box["height"])) * scale)
        if x2 <= x1 or y2 <= y1:
            continue
        for py in range(y1, y2):
            for px in range(x1, x2):
                all_rids.append(rid)
                all_xs.append(px)
                all_ys.append(py)

    return RegionPixels(
        region_ids=np.array(all_rids, dtype=np.int64),
        xs=np.array(all_xs, dtype=np.int64),
        ys=np.array(all_ys, dtype=np.int64),
    )


def polygons_to_panoptic_mask(
    polygons: Sequence[Sequence[Sequence[float]]],
    labels: Sequence[int],
    image_shape: Tuple[int, int],
    scale_x: float = 1.0,
    scale_y: float = 1.0,
) -> Tuple[np.ndarray, List[Dict[str, int]]]:
    """Rasterize non-overlapping polygons into a panoptic label map.

    Each polygon is painted with a unique segment id (starting at 1).
    Background is 0.  A ``segments_info`` list maps each segment id to
    its class ``label_id``.

    Args:
        polygons: Sequence of polygons, each a sequence of ``[x, y]`` vertices.
        labels: Parallel sequence of integer class labels, one per polygon.
        image_shape: ``(height, width)`` of the output map.
        scale_x: Optional horizontal scale factor applied to vertices before
            rasterization (default 1.0).
        scale_y: Optional vertical scale factor (default 1.0).

    Returns:
        A tuple ``(segmentation_map, segments_info)`` where
        ``segmentation_map`` is an ``int32`` array of shape ``(H, W)`` and
        ``segments_info`` is a list of dicts with ``"id"`` and ``"label_id"``.
    """
    height, width = image_shape
    seg_map = np.zeros((height, width), dtype=np.int32)
    segments_info: List[Dict[str, int]] = []

    for seg_idx, (polygon, label) in enumerate(zip(polygons, labels), start=1):
        flat = []
        for pt in polygon:
            flat.extend([pt[0] * scale_x, pt[1] * scale_y])
        if len(flat) < 6:
            continue

        img = Image.new("L", (width, height), 0)
        ImageDraw.Draw(img).polygon(flat, fill=seg_idx)
        mask_np = np.array(img, dtype=np.int32)

        # Only overwrite background pixels (first-write-wins for overlaps)
        roi = seg_map == 0
        seg_map[roi] = mask_np[roi]

        segments_info.append({"id": seg_idx, "label_id": int(label)})

    return seg_map, segments_info


def hf_instance_seg_to_masks(
    result: Dict[str, Any],
    id_to_class: Optional[Dict[int, Label]] = None,
    score_threshold: float = 0.5,
) -> List[MaskInstance]:
    """Convert a HuggingFace ``post_process_instance_segmentation`` result to
    a list of :class:`~mote_error.types.MaskInstance` objects.

    Works with any HuggingFace model that uses the standard instance
    segmentation post-processing pipeline (Mask2Former, MaskFormer, etc.).

    Args:
        result: A single-image result dict from
            ``processor.post_process_instance_segmentation(..., target_sizes=...)``.
            Supports either:
            1) ``{"masks", "labels", "scores"}`` where masks are ``(N, H, W)``, or
            2) ``{"segmentation", "segments_info"}`` where the segmentation map is
               ``(H, W)`` and each item in ``segments_info`` has ``id`` and ``label_id``
               (and optionally ``score``).
        id_to_class: Optional mapping from integer label id to a class label
            (str or int).  When ``None``, the raw integer label id is used.
        score_threshold: Predictions with a confidence score below this value
            are discarded (default ``0.5``).

    Returns:
        List of :class:`~mote_error.types.MaskInstance` objects, one per
        prediction that passes the score threshold.  Masks are 2D boolean
        numpy arrays at the resolution set by ``target_sizes`` during
        post-processing.
    """
    def _to_numpy(x: Any) -> np.ndarray:
        if hasattr(x, "detach"):
            x = x.detach()
        if hasattr(x, "cpu"):
            x = x.cpu()
        return np.asarray(x)

    out: List[MaskInstance] = []

    if "masks" in result and "labels" in result and "scores" in result:
        masks = _to_numpy(result["masks"]).astype(bool)
        labels = _to_numpy(result["labels"])
        scores = _to_numpy(result["scores"])
        for i, (mask, label, score) in enumerate(zip(masks, labels, scores)):
            if float(score) < score_threshold:
                continue
            cls: Label = id_to_class[int(label)] if id_to_class is not None else int(label)
            out.append(MaskInstance(mask=mask, label=cls, score=float(score), pred_id=i))
        return out

    if "segmentation" in result and "segments_info" in result:
        seg_map = _to_numpy(result["segmentation"])
        for i, seg in enumerate(result["segments_info"]):
            score = float(seg.get("score", 1.0))
            if score < score_threshold:
                continue
            mask = seg_map == seg["id"]
            label_id = int(seg["label_id"])
            cls: Label = id_to_class[label_id] if id_to_class is not None else label_id
            out.append(MaskInstance(mask=mask, label=cls, score=score, pred_id=i))
        return out

    raise KeyError(
        "Unsupported HF instance segmentation result format. "
        f"Expected keys ('masks','labels','scores') or ('segmentation','segments_info'), got: {list(result.keys())}"
    )


def hf_panoptic_seg_to_masks(
    result: Dict[str, Any],
    id_to_class: Optional[Dict[int, Label]] = None,
    things_only: bool = True,
) -> List[MaskInstance]:
    """Convert a HuggingFace ``post_process_panoptic_segmentation`` result to
    a list of :class:`~mote_error.types.MaskInstance` objects.

    Works with any HuggingFace model that uses the standard panoptic
    segmentation post-processing pipeline (Mask2Former, MaskFormer, etc.).

    Args:
        result: A single-image result dict with keys ``"segmentation"``
            (int Tensor of shape ``(H, W)`` where each pixel holds a segment
            id) and ``"segments_info"`` (list of dicts with keys ``"id"``,
            ``"label_id"``, ``"was_fused"``, and optionally ``"score"``).
            Typically one element of the list returned by
            ``processor.post_process_panoptic_segmentation(..., target_sizes=...)``.
        id_to_class: Optional mapping from integer label id to a class label
            (str or int).  When ``None``, the raw integer label id is used.
        things_only: When ``True`` (default), segments with ``was_fused=True``
            ("stuff" categories) are skipped, keeping only countable instance
            ("things") segments.

    Returns:
        List of :class:`~mote_error.types.MaskInstance` objects, one per
        retained segment.  Masks are 2D boolean numpy arrays at the resolution
        set by ``target_sizes`` during post-processing.
    """
    seg_map = result["segmentation"].cpu().numpy()
    out: List[MaskInstance] = []
    for i, seg in enumerate(result["segments_info"]):
        if things_only and seg.get("was_fused", False):
            continue
        mask = seg_map == seg["id"]
        cls: Label = id_to_class[seg["label_id"]] if id_to_class is not None else seg["label_id"]
        out.append(MaskInstance(mask=mask, label=cls, score=seg.get("score"), pred_id=i))
    return out


def build_ssu_to_class(
    gt_boxes: Sequence[BBox],
    *,
    class_key: str = "ssu_class",
    ssu_id_key: str = "ssu_id",
) -> Dict[int, Label]:
    """Build a mapping from SSU id to class label from ground-truth annotation boxes.

    Intended to be called with the same boxes passed to ``boxes_to_gt_ssu_map``,
    producing the companion ``ssu_to_class`` dict required by the class-level
    MOTe metrics in ``class_metrics``.

    Args:
        gt_boxes: Ground-truth annotation boxes, each containing at minimum
            ``ssu_id_key`` and ``class_key`` entries.
        class_key: Key in each box dict that holds the class label.
        ssu_id_key: Key in each box dict that holds the integer SSU id.

    Returns:
        Dict mapping integer SSU id → class label.
    """
    return {int(b[ssu_id_key]): b[class_key] for b in gt_boxes}


def calculate_intersection_area(box1: BBox, box2: BBox) -> float:
    """Calculate the intersection area between two bounding boxes.

    Args:
        box1: First bounding box dict with keys ``"x"``, ``"y"``, ``"width"``,
            and ``"height"``.
        box2: Second bounding box dict in the same format.

    Returns:
        The area of the overlapping region, or ``0.0`` if the boxes do not
        intersect.
    """
    x1_min = box1["x"]
    y1_min = box1["y"]
    x1_max = box1["x"] + box1["width"]
    y1_max = box1["y"] + box1["height"]

    x2_min = box2["x"]
    y2_min = box2["y"]
    x2_max = box2["x"] + box2["width"]
    y2_max = box2["y"] + box2["height"]

    inter_x_min = max(x1_min, x2_min)
    inter_y_min = max(y1_min, y2_min)
    inter_x_max = min(x1_max, x2_max)
    inter_y_max = min(y1_max, y2_max)

    if inter_x_max > inter_x_min and inter_y_max > inter_y_min:
        return (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
    return 0.0


def get_intersection_box(box1: BBox, box2: BBox) -> Optional[Dict[str, float]]:
    """Return the bounding box of the intersection of two boxes, if any.

    Args:
        box1: First bounding box dict with keys ``"x"``, ``"y"``, ``"width"``,
            and ``"height"``.
        box2: Second bounding box dict in the same format.

    Returns:
        A dict with keys ``"x"``, ``"y"``, ``"width"``, ``"height"``
        describing the intersection region, or ``None`` if the boxes do not
        overlap.
    """
    x1_min = box1["x"]
    y1_min = box1["y"]
    x1_max = box1["x"] + box1["width"]
    y1_max = box1["y"] + box1["height"]

    x2_min = box2["x"]
    y2_min = box2["y"]
    x2_max = box2["x"] + box2["width"]
    y2_max = box2["y"] + box2["height"]

    inter_x_min = max(x1_min, x2_min)
    inter_y_min = max(y1_min, y2_min)
    inter_x_max = min(x1_max, x2_max)
    inter_y_max = min(y1_max, y2_max)

    if inter_x_max > inter_x_min and inter_y_max > inter_y_min:
        return {
            "x": inter_x_min,
            "y": inter_y_min,
            "width": inter_x_max - inter_x_min,
            "height": inter_y_max - inter_y_min,
        }
    return None


def calculate_union_area_from_boxes(boxes: Sequence[BBox]) -> float:
    """Calculate the total union area of a collection of bounding boxes.

    Uses a coordinate-compression grid: the x and y extents of all boxes are
    used to define a grid of cells, and each cell is counted once if its
    centre point falls inside any box.

    Args:
        boxes: Sequence of bounding box dicts with keys ``"x"``, ``"y"``,
            ``"width"``, and ``"height"``.

    Returns:
        The union area as a float, or ``0.0`` if ``boxes`` is empty.
    """
    if not boxes:
        return 0.0

    xs = set()
    ys = set()
    for box in boxes:
        xs.add(box["x"])
        xs.add(box["x"] + box["width"])
        ys.add(box["y"])
        ys.add(box["y"] + box["height"])

    sorted_xs = sorted(list(xs))
    sorted_ys = sorted(list(ys))

    union_area = 0.0

    for i in range(len(sorted_xs) - 1):
        for j in range(len(sorted_ys) - 1):
            x1, x2 = sorted_xs[i], sorted_xs[i + 1]
            y1, y2 = sorted_ys[j], sorted_ys[j + 1]

            cell_mid_x = (x1 + x2) / 2
            cell_mid_y = (y1 + y2) / 2

            covered = False
            for box in boxes:
                if (
                    box["x"] <= cell_mid_x <= box["x"] + box["width"]
                    and box["y"] <= cell_mid_y <= box["y"] + box["height"]
                ):
                    covered = True
                    break

            if covered:
                union_area += (x2 - x1) * (y2 - y1)

    return union_area
