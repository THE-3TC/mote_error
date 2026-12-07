"""Ground truth and predictions for :func:`~mote_error.evaluation.evaluate`.

Every input format reaches the metrics through a named converter, such as
:meth:`Predictions.from_ultralytics` or :meth:`GroundTruth.from_coco`. Nothing
is auto-detected: a bare ``(N, 4)`` array could be ``xywh``, ``xyxy`` or
``cxcywh``, in pixels or normalised, and guessing wrong gives a plausible but
wrong score. The converter's name states the format instead.

Internally each object holds one of two forms:

- **boxes**: an ``(N, 4)`` float array of ``[x, y, width, height]`` in pixels.
  When both sides are boxes, MOTe is computed analytically without a raster.
- **shapes**: one entry per region, each a mask, a set of polygons or a COCO
  RLE. These are rasterised onto a shared canvas when evaluated.

Coordinates are in the pixel frame of ``image_size``, given as
``(width, height)``. Predictions made at a different resolution from the
ground truth are rescaled to it, provided both sizes are known.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

from mote_error.adapters import pixel_edge
from mote_error.types import Label, MaskInstance, RegionChars

ImageSize = Tuple[int, int]  # (width, height)
BOX_FORMATS = ("xywh", "xyxy", "cxcywh")

# A shape is ("mask", bool array), ("polygons", [(K, 2) arrays]) or ("rle", dict).
Shape = Tuple[str, Any]


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _to_numpy(x: Any) -> np.ndarray:
    """Convert a tensor-like (torch, numpy, list) to a numpy array."""
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    if hasattr(x, "numpy"):
        x = x.numpy()
    return np.asarray(x)


def _check_image_size(image_size: Any, name: str = "image_size") -> ImageSize:
    if image_size is None:
        raise ValueError(f"{name} is required: pass (width, height) in pixels")
    if len(image_size) != 2:
        raise ValueError(f"{name} must be (width, height), got {image_size!r}")
    w, h = int(image_size[0]), int(image_size[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"{name} must be positive, got {image_size!r}")
    return w, h


def boxes_to_xywh(
    boxes: Any,
    fmt: str,
    *,
    normalized: bool = False,
    image_size: Optional[ImageSize] = None,
) -> np.ndarray:
    """Convert an ``(N, 4)`` box array to pixel ``[x, y, width, height]``.

    Args:
        boxes: ``(N, 4)`` array-like (numpy, torch, list).
        fmt: ``"xywh"`` (top-left corner and size), ``"xyxy"`` (two corners)
            or ``"cxcywh"`` (centre and size).
        normalized: Whether coordinates are fractions of the image size.
        image_size: ``(width, height)``; required when ``normalized`` is True.

    Returns:
        ``(N, 4)`` float64 array of pixel ``[x, y, width, height]``.
    """
    if fmt not in BOX_FORMATS:
        raise ValueError(f"fmt must be one of {BOX_FORMATS}, got {fmt!r}")
    arr = _to_numpy(boxes).astype(np.float64)
    if arr.size == 0:
        return np.zeros((0, 4), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"boxes must have shape (N, 4), got {arr.shape}")
    a, b, c, d = arr.T
    if fmt == "xywh":
        out = np.stack([a, b, c, d], axis=1)
    elif fmt == "xyxy":
        out = np.stack([a, b, c - a, d - b], axis=1)
    else:
        out = np.stack([a - c / 2, b - d / 2, c, d], axis=1)
    if normalized:
        w, h = _check_image_size(image_size)
        out = out * np.array([w, h, w, h], dtype=np.float64)
    if np.any(out[:, 2:] < 0):
        raise ValueError(
            f"boxes have negative width or height after reading them as {fmt!r}; "
            "check the fmt argument"
        )
    return out


def _filter_scores(
    scores: Optional[np.ndarray], score_threshold: Optional[float], n: int
) -> np.ndarray:
    """Boolean keep-mask for a score threshold (all True when unused)."""
    if score_threshold is None:
        return np.ones(n, dtype=bool)
    if scores is None:
        raise ValueError("score_threshold was given but these predictions have no scores")
    return scores >= score_threshold


def _subset(values: Optional[Sequence[Any]], keep: np.ndarray) -> Optional[List[Any]]:
    if values is None:
        return None
    return [v for v, k in zip(values, keep) if k]


def _as_polygon(points: Any) -> np.ndarray:
    """Accept ``[[x, y], ...]`` or a flat ``[x1, y1, x2, y2, ...]`` list."""
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim == 1:
        if arr.size % 2:
            raise ValueError("a flat polygon must have an even number of values")
        arr = arr.reshape(-1, 2)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"a polygon must be (K, 2) points, got shape {arr.shape}")
    return arr


def _fill_polygon(poly: np.ndarray, canvas: ImageSize) -> np.ndarray:
    """Pixels whose centre lies inside ``poly`` (even-odd rule).

    Pixel ``(i, j)`` covers ``[i, i+1) x [j, j+1)`` and is filled when its
    centre ``(i+0.5, j+0.5)`` is inside, so a rectangle fills exactly the
    pixels the box route does, unlike PIL, which also fills boundary pixels.
    """
    cw, ch = canvas
    out = np.zeros((ch, cw), dtype=bool)
    y_lo = max(0, int(np.floor(poly[:, 1].min() - 0.5)))
    y_hi = min(ch, int(np.ceil(poly[:, 1].max() - 0.5)) + 1)
    if y_hi <= y_lo:
        return out
    rows = np.arange(y_lo, y_hi)
    cy = rows + 0.5
    x0, y0 = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    # edges crossing each row's centre line, half-open in y so vertices count once
    crosses = (y0[None, :] <= cy[:, None]) != (y1[None, :] <= cy[:, None])
    with np.errstate(divide="ignore", invalid="ignore"):
        xs = x0 + (cy[:, None] - y0) * (x1 - x0) / (y1 - y0)
    xs = np.sort(np.where(crosses, xs, np.inf), axis=1)
    # +1 where a span starts, -1 where it ends: pixel i is in [a, b) when a <= i + 0.5 < b
    starts = np.clip(np.ceil(xs - 0.5), 0, cw)
    sign = np.where(np.arange(xs.shape[1]) % 2 == 0, 1, -1)
    valid = np.isfinite(xs)
    diff = np.zeros((len(rows), cw + 1), dtype=np.int32)
    r, k = np.nonzero(valid)
    np.add.at(diff, (r, starts[r, k].astype(int)), sign[k])
    out[y_lo:y_hi] = np.cumsum(diff[:, :cw], axis=1) > 0
    return out


def _rasterise(shape: Shape, src: ImageSize, canvas: ImageSize) -> np.ndarray:
    """Draw one shape, given in the ``src`` pixel frame, onto a ``canvas`` mask."""
    kind, data = shape
    cw, ch = canvas
    sx, sy = cw / src[0], ch / src[1]
    if kind == "polygons":
        out = np.zeros((ch, cw), dtype=bool)
        for poly in data:
            if len(poly) >= 3:
                out |= _fill_polygon(np.asarray(poly, dtype=np.float64) * [sx, sy], (cw, ch))
        return out
    if kind == "rle":
        from pycocotools import mask as mask_utils

        rle = data
        if isinstance(rle.get("counts"), list):
            rle = mask_utils.frPyObjects(rle, *rle["size"])
        data = mask_utils.decode(rle).astype(bool)
        kind = "mask"
    if kind == "mask":
        if data.shape == (ch, cw):
            return data.astype(bool, copy=False)
        img = Image.fromarray(data.astype(np.uint8) * 255)
        return np.array(img.resize((cw, ch), Image.NEAREST)) > 0
    raise ValueError(f"unknown shape kind {kind!r}")


def _box_shape(box: np.ndarray) -> Shape:
    """A pixel xywh box as a polygon shape, for mixing with other shapes."""
    x, y, w, h = box
    return ("polygons", [np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])])


def _paint_box(canvas: np.ndarray, box: np.ndarray, sx: float, sy: float, value: Any) -> None:
    """Fill an xywh box (source pixels) on a canvas, by the pixel-centre rule."""
    ch, cw = canvas.shape
    x1 = max(0, min(cw, pixel_edge(box[0] * sx)))
    y1 = max(0, min(ch, pixel_edge(box[1] * sy)))
    x2 = max(0, min(cw, pixel_edge((box[0] + box[2]) * sx)))
    y2 = max(0, min(ch, pixel_edge((box[1] + box[3]) * sy)))
    if x2 > x1 and y2 > y1:
        if canvas.dtype == bool:
            canvas[y1:y2, x1:x2] = value
        else:
            roi = canvas[y1:y2, x1:x2]
            roi[roi == 0] = value


def _load_json(source: Any) -> Any:
    if isinstance(source, (str, Path)):
        return json.loads(Path(source).read_text())
    return source


def _coco_shape(segmentation: Any) -> Optional[Shape]:
    """A COCO ``segmentation`` field as a shape (polygons or RLE)."""
    if not segmentation:
        return None
    if isinstance(segmentation, dict):
        return ("rle", segmentation)
    return ("polygons", [_as_polygon(p) for p in segmentation])


def _coco_parts(
    coco: Any, image_id: Optional[Any]
) -> Tuple[List[Dict[str, Any]], Dict[Any, Any], Optional[ImageSize]]:
    """Split a COCO dataset dict or result list into (annotations, id->name, size)."""
    coco = _load_json(coco)
    if isinstance(coco, Mapping):
        anns = list(coco.get("annotations", []))
        names = {c["id"]: c.get("name", c["id"]) for c in coco.get("categories", [])}
        images = list(coco.get("images", []))
    elif isinstance(coco, Sequence):
        anns, names, images = list(coco), {}, []
    else:
        raise TypeError("coco must be a COCO dict, a list of COCO results, or a path to either")

    ids = {a.get("image_id") for a in anns} | {im.get("id") for im in images}
    ids.discard(None)
    if image_id is None:
        if len(ids) > 1:
            raise ValueError(
                f"this COCO data holds {len(ids)} images; pass image_id to choose one"
            )
        image_id = next(iter(ids), None)
    anns = [a for a in anns if a.get("image_id") == image_id]

    size = None
    for im in images:
        if im.get("id") == image_id and "width" in im and "height" in im:
            size = (int(im["width"]), int(im["height"]))
    return anns, names, size


def _coco_attr(ann: Mapping[str, Any], key: str) -> Any:
    """Look a key up on a COCO annotation, then in its ``attributes`` dict (CVAT style)."""
    if key in ann:
        return ann[key]
    attrs = ann.get("attributes")
    if isinstance(attrs, Mapping) and key in attrs:
        return attrs[key]
    raise KeyError(f"annotation {ann.get('id')!r} has no {key!r} field")


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Predictions:
    """Predicted regions for one page. Build one with a ``from_*`` constructor.

    Attributes:
        boxes: ``(N, 4)`` pixel ``[x, y, width, height]``, or None when the
            regions are shapes.
        shapes: Per-region masks, polygons or RLEs, or None when the regions
            are boxes.
        labels: Optional class label per region, used by per-class MOTe.
        scores: Optional confidence per region.
        image_size: ``(width, height)`` of the pixel frame the regions are in,
            or None to assume the ground truth's frame.
    """

    boxes: Optional[np.ndarray] = None
    shapes: Optional[List[Shape]] = None
    labels: Optional[List[Label]] = None
    scores: Optional[np.ndarray] = None
    image_size: Optional[ImageSize] = None

    def __post_init__(self) -> None:
        if (self.boxes is None) == (self.shapes is None):
            raise ValueError("Predictions needs exactly one of boxes or shapes")
        n = len(self)
        if self.labels is not None and len(self.labels) != n:
            raise ValueError(f"got {len(self.labels)} labels for {n} predictions")
        if self.scores is not None and len(self.scores) != n:
            raise ValueError(f"got {len(self.scores)} scores for {n} predictions")

    def __len__(self) -> int:
        return len(self.boxes) if self.boxes is not None else len(self.shapes)

    @property
    def is_boxes(self) -> bool:
        return self.boxes is not None

    def __repr__(self) -> str:
        kind = "boxes" if self.is_boxes else "shapes"
        return f"Predictions({len(self)} {kind}, image_size={self.image_size})"

    def bounding_boxes(self) -> np.ndarray:
        """``(N, 4)`` pixel ``[x, y, width, height]`` enclosing each region."""
        if self.boxes is not None:
            return self.boxes
        out = np.zeros((len(self), 4), dtype=np.float64)
        for i, (kind, data) in enumerate(self.shapes):
            if kind == "polygons":
                pts = np.concatenate(data)
                x0, y0 = pts.min(axis=0)
                x1, y1 = pts.max(axis=0)
            else:
                if kind == "rle":
                    data = _rasterise((kind, data), tuple(data["size"][::-1]), tuple(data["size"][::-1]))
                yy, xx = np.nonzero(data)
                if len(xx) == 0:
                    continue
                x0, y0, x1, y1 = xx.min(), yy.min(), xx.max() + 1, yy.max() + 1
            out[i] = (x0, y0, x1 - x0, y1 - y0)
        return out

    def crops(self, image: np.ndarray) -> List[np.ndarray]:
        """Cut each region's bounding box out of ``image``, in order, e.g. to run OCR on.

        ``image`` may be at a different resolution from the predictions'
        frame; the boxes are scaled to it. The list lines up with the
        predictions, so OCR on it gives the per-region strings :func:`cev` takes::

            texts = [pytesseract.image_to_string(c) for c in preds.crops(image)]
        """
        image = np.asarray(image)
        h, w = image.shape[:2]
        fw, fh = self.image_size if self.image_size is not None else (w, h)
        sx, sy = w / fw, h / fh
        out = []
        for x, y, bw, bh in self.bounding_boxes():
            x0 = int(np.clip(np.floor(x * sx), 0, w))
            y0 = int(np.clip(np.floor(y * sy), 0, h))
            x1 = int(np.clip(np.ceil((x + bw) * sx), 0, w))
            y1 = int(np.clip(np.ceil((y + bh) * sy), 0, h))
            out.append(image[y0:y1, x0:x1])
        return out

    # -- generic -----------------------------------------------------------

    @classmethod
    def from_boxes(
        cls,
        boxes: Any,
        fmt: str,
        *,
        normalized: bool = False,
        image_size: Optional[ImageSize] = None,
        labels: Optional[Sequence[Label]] = None,
        scores: Any = None,
        score_threshold: Optional[float] = None,
    ) -> "Predictions":
        """Predictions from an ``(N, 4)`` box array.

        Args:
            boxes: ``(N, 4)`` array-like (numpy, torch, list).
            fmt: ``"xywh"``, ``"xyxy"`` or ``"cxcywh"``. Required, because the
                array alone cannot say which.
            normalized: Coordinates are fractions of the image size.
            image_size: ``(width, height)`` of the frame the boxes are in.
                Required when ``normalized``; otherwise the ground truth's
                frame is assumed.
            labels: Optional class label per box.
            scores: Optional confidence per box.
            score_threshold: Drop boxes scoring below this.
        """
        xywh = boxes_to_xywh(boxes, fmt, normalized=normalized, image_size=image_size)
        sc = None if scores is None else _to_numpy(scores).astype(float).reshape(-1)
        keep = _filter_scores(sc, score_threshold, len(xywh))
        return cls(
            boxes=xywh[keep],
            labels=_subset(list(labels) if labels is not None else None, keep),
            scores=None if sc is None else sc[keep],
            image_size=_check_image_size(image_size) if image_size is not None else None,
        )

    @classmethod
    def from_masks(
        cls,
        masks: Any,
        *,
        labels: Optional[Sequence[Label]] = None,
        scores: Any = None,
        score_threshold: Optional[float] = None,
    ) -> "Predictions":
        """Predictions from binary masks.

        Args:
            masks: An ``(N, H, W)`` array or tensor, a list of ``(H, W)``
                arrays, or a list of :class:`~mote_error.types.MaskInstance`
                (whose labels and scores are used unless given here). All
                masks must share one size, which becomes ``image_size``.
            labels: Optional class label per mask.
            scores: Optional confidence per mask.
            score_threshold: Drop masks scoring below this.
        """
        if isinstance(masks, (list, tuple)) and masks and isinstance(masks[0], MaskInstance):
            if labels is None and any(m.label is not None for m in masks):
                labels = [m.label for m in masks]
            if scores is None and all(m.score is not None for m in masks):
                scores = [m.score for m in masks]
            masks = [m.mask for m in masks]
        if isinstance(masks, (list, tuple)):
            arrs = [_to_numpy(m).astype(bool) for m in masks]
        else:
            stack = _to_numpy(masks)
            if stack.ndim != 3:
                raise ValueError(f"masks must be (N, H, W), got shape {stack.shape}")
            arrs = [m.astype(bool) for m in stack]
        if any(m.ndim != 2 for m in arrs):
            raise ValueError("each mask must be 2D")
        if len({m.shape for m in arrs}) > 1:
            raise ValueError("all masks must have the same shape")
        size = (arrs[0].shape[1], arrs[0].shape[0]) if arrs else None

        sc = None if scores is None else _to_numpy(scores).astype(float).reshape(-1)
        keep = _filter_scores(sc, score_threshold, len(arrs))
        return cls(
            shapes=[("mask", m) for m, k in zip(arrs, keep) if k],
            labels=_subset(list(labels) if labels is not None else None, keep),
            scores=None if sc is None else sc[keep],
            image_size=size,
        )

    @classmethod
    def from_polygons(
        cls,
        polygons: Sequence[Any],
        *,
        image_size: Optional[ImageSize] = None,
        normalized: bool = False,
        labels: Optional[Sequence[Label]] = None,
        scores: Any = None,
        score_threshold: Optional[float] = None,
    ) -> "Predictions":
        """Predictions from polygons, one per region.

        Args:
            polygons: Per region, either ``[[x, y], ...]`` or a flat
                ``[x1, y1, x2, y2, ...]`` list.
            image_size: ``(width, height)`` of the frame the points are in.
                Required when ``normalized``.
            normalized: Points are fractions of the image size.
            labels: Optional class label per polygon.
            scores: Optional confidence per polygon.
            score_threshold: Drop polygons scoring below this.
        """
        polys = [_as_polygon(p) for p in polygons]
        if normalized:
            w, h = _check_image_size(image_size)
            polys = [p * np.array([w, h]) for p in polys]
        sc = None if scores is None else _to_numpy(scores).astype(float).reshape(-1)
        keep = _filter_scores(sc, score_threshold, len(polys))
        return cls(
            shapes=[("polygons", [p]) for p, k in zip(polys, keep) if k],
            labels=_subset(list(labels) if labels is not None else None, keep),
            scores=None if sc is None else sc[keep],
            image_size=_check_image_size(image_size) if image_size is not None else None,
        )

    # -- model and file formats -------------------------------------------

    @classmethod
    def from_ultralytics(
        cls,
        result: Any,
        *,
        use_masks: bool = True,
        score_threshold: Optional[float] = None,
    ) -> "Predictions":
        """Predictions from one Ultralytics ``Results`` object (YOLO, RT-DETR, DocLayout-YOLO).

        Pass one element of what ``model.predict(...)`` returns. Boxes are read
        in the original image's pixels, so no resizing is needed.

        Args:
            result: A single ``ultralytics.engine.results.Results``.
            use_masks: For segmentation models, use the mask polygons rather
                than the boxes (default True). Detection models have no masks
                and always use boxes.
            score_threshold: Drop regions scoring below this.
        """
        if isinstance(result, (list, tuple)):
            raise TypeError(
                "pass a single Results object, e.g. model.predict(img)[0], "
                "and build one Predictions per page"
            )
        h, w = (int(v) for v in result.orig_shape[:2])
        names = getattr(result, "names", None) or {}
        b = result.boxes
        if b is None:
            raise ValueError("this Results object has no boxes")
        cls_ids = _to_numpy(b.cls).astype(int).reshape(-1)
        labels = [names.get(int(c), int(c)) for c in cls_ids]
        scores = _to_numpy(b.conf).astype(float).reshape(-1)

        masks = getattr(result, "masks", None)
        if use_masks and masks is not None:
            # masks.xy holds polygons in original-image pixels
            return cls.from_polygons(
                [np.asarray(p) for p in masks.xy],
                image_size=(w, h),
                labels=labels,
                scores=scores,
                score_threshold=score_threshold,
            )
        return cls.from_boxes(
            b.xyxy,
            "xyxy",
            image_size=(w, h),
            labels=labels,
            scores=scores,
            score_threshold=score_threshold,
        )

    @classmethod
    def from_yolo_txt(
        cls,
        source: Union[str, Path],
        *,
        image_size: ImageSize,
        class_names: Optional[Union[Sequence[str], Mapping[int, str]]] = None,
        score_threshold: Optional[float] = None,
    ) -> "Predictions":
        """Predictions from a YOLO label file, as written by ``save_txt=True``.

        Each line is ``class cx cy w h [conf]`` for detection, or
        ``class x1 y1 x2 y2 ... [conf]`` for segmentation, with coordinates
        normalised to the image size.

        Args:
            source: Path to the ``.txt`` file, or its contents as a string
                containing a newline.
            image_size: ``(width, height)`` of the image the labels describe.
            class_names: Optional class names, indexed by class id.
            score_threshold: Drop regions scoring below this. Requires the
                file to have been saved with ``save_conf=True``.
        """
        size = _check_image_size(image_size)
        text = source if isinstance(source, str) and "\n" in source else Path(source).read_text()

        shapes: List[Shape] = []
        all_boxes: List[np.ndarray] = []
        labels: List[Label] = []
        scores: List[Optional[float]] = []
        scale = np.array(size, dtype=np.float64)
        for lineno, line in enumerate(text.splitlines(), start=1):
            parts = line.split()
            if not parts:
                continue
            cls_id, vals = int(float(parts[0])), [float(v) for v in parts[1:]]
            conf: Optional[float] = None
            if len(vals) in (4, 5):
                if len(vals) == 5:
                    conf = vals.pop()
                box = boxes_to_xywh([vals], "cxcywh", normalized=True, image_size=size)[0]
                all_boxes.append(box)
                shapes.append(_box_shape(box))
            elif len(vals) >= 6:
                if len(vals) % 2:
                    conf = vals.pop()
                shapes.append(("polygons", [np.asarray(vals).reshape(-1, 2) * scale]))
                all_boxes.append(None)  # type: ignore[arg-type]
            else:
                raise ValueError(f"line {lineno}: cannot read {len(vals)} values as a YOLO label")
            if class_names is not None:
                labels.append(class_names[cls_id])
            else:
                labels.append(cls_id)
            scores.append(conf)

        has_conf = [s is not None for s in scores]
        if any(has_conf) and not all(has_conf):
            raise ValueError("some lines have a confidence value and some do not")
        sc = np.array(scores, dtype=float) if scores and all(has_conf) else None
        keep = _filter_scores(sc, score_threshold, len(shapes))

        common = dict(
            labels=_subset(labels, keep),
            scores=None if sc is None else sc[keep],
            image_size=size,
        )
        if all(b is not None for b in all_boxes):
            boxes = np.array(all_boxes, dtype=np.float64).reshape(-1, 4)
            return cls(boxes=boxes[keep], **common)
        return cls(shapes=[s for s, k in zip(shapes, keep) if k], **common)

    @classmethod
    def from_coco(
        cls,
        coco: Any,
        *,
        image_id: Any = None,
        use_segmentation: bool = False,
        image_size: Optional[ImageSize] = None,
        score_threshold: Optional[float] = None,
    ) -> "Predictions":
        """Predictions from COCO-format data.

        Args:
            coco: A COCO results list (``[{"image_id", "category_id", "bbox",
                "score"}, ...]``), a full COCO dataset dict, or a path to a
                JSON file of either. ``bbox`` is ``[x, y, width, height]`` in
                pixels.
            image_id: Which image to take. Required when the data holds more
                than one.
            use_segmentation: Use each annotation's ``segmentation`` (polygons
                or RLE) instead of its ``bbox``.
            image_size: ``(width, height)``, if the data does not record it.
            score_threshold: Drop regions scoring below this.
        """
        anns, names, size = _coco_parts(coco, image_id)
        size = _check_image_size(image_size) if image_size is not None else size
        labels = [names.get(a.get("category_id"), a.get("category_id")) for a in anns]
        has_score = ["score" in a for a in anns]
        sc = np.array([a["score"] for a in anns], dtype=float) if anns and all(has_score) else None
        keep = _filter_scores(sc, score_threshold, len(anns))
        common = dict(
            labels=_subset(labels, keep),
            scores=None if sc is None else sc[keep],
            image_size=size,
        )
        if use_segmentation:
            shapes = []
            for a, k in zip(anns, keep):
                if not k:
                    continue
                shape = _coco_shape(a.get("segmentation"))
                if shape is None:
                    raise ValueError(f"annotation {a.get('id')!r} has no segmentation")
                shapes.append(shape)
            return cls(shapes=shapes, **common)
        boxes = np.array([a["bbox"] for a in anns], dtype=np.float64).reshape(-1, 4)
        return cls(boxes=boxes[keep], **common)

    @classmethod
    def from_hf_detection(
        cls,
        result: Mapping[str, Any],
        *,
        id2label: Optional[Mapping[int, Label]] = None,
        image_size: Optional[ImageSize] = None,
        score_threshold: Optional[float] = None,
    ) -> "Predictions":
        """Predictions from HuggingFace ``post_process_object_detection`` output.

        Pass one element of the returned list. Its ``boxes`` are ``xyxy`` in
        the pixels of the ``target_sizes`` given to the post-processor.

        Args:
            result: Dict with ``"boxes"``, ``"scores"`` and ``"labels"``.
            id2label: Optional label names, e.g. ``model.config.id2label``.
            image_size: ``(width, height)`` of ``target_sizes``, if it differs
                from the ground truth's frame.
            score_threshold: Drop boxes scoring below this.
        """
        ids = _to_numpy(result["labels"]).astype(int).reshape(-1)
        labels = [id2label[i] if id2label is not None else i for i in ids]
        return cls.from_boxes(
            result["boxes"],
            "xyxy",
            image_size=image_size,
            labels=labels,
            scores=result["scores"],
            score_threshold=score_threshold,
        )

    @classmethod
    def from_hf_instance_seg(
        cls,
        result: Mapping[str, Any],
        *,
        id2label: Optional[Mapping[int, Label]] = None,
        score_threshold: float = 0.5,
    ) -> "Predictions":
        """Predictions from HuggingFace ``post_process_instance_segmentation`` output."""
        from mote_error.adapters import hf_instance_seg_to_masks

        return cls.from_masks(
            hf_instance_seg_to_masks(result, id2label, score_threshold=score_threshold)
        )

    @classmethod
    def from_hf_panoptic_seg(
        cls,
        result: Mapping[str, Any],
        *,
        id2label: Optional[Mapping[int, Label]] = None,
        things_only: bool = True,
    ) -> "Predictions":
        """Predictions from HuggingFace ``post_process_panoptic_segmentation`` output."""
        from mote_error.adapters import hf_panoptic_seg_to_masks

        return cls.from_masks(hf_panoptic_seg_to_masks(result, id2label, things_only=things_only))


# ---------------------------------------------------------------------------
# Ground truth
# ---------------------------------------------------------------------------

PER_REGION = "per_region"

_PER_REGION_WARNING = (
    "No SSU ids were given, so each ground-truth region is treated as its own "
    "SSU. MOTe still works, but Trespass then counts any prediction spanning "
    "two regions, even regions that belong together. Pass ssu_ids "
    "(or ssu_key for COCO) to group them, or ssu_ids='per_region' to accept "
    "this and silence the warning."
)


def _resolve_ssu_ids(ssu_ids: Any, n: int) -> np.ndarray:
    if ssu_ids is None or (isinstance(ssu_ids, str) and ssu_ids == PER_REGION):
        if ssu_ids is None:
            warnings.warn(_PER_REGION_WARNING, UserWarning, stacklevel=3)
        return np.arange(1, n + 1, dtype=np.int64)
    if isinstance(ssu_ids, str):
        raise ValueError(f"ssu_ids must be a sequence of ints or {PER_REGION!r}, got {ssu_ids!r}")
    ids = _to_numpy(ssu_ids).reshape(-1)
    if len(ids) != n:
        raise ValueError(f"got {len(ids)} ssu_ids for {n} regions")
    if not np.issubdtype(ids.dtype, np.number):
        example = next((v for v in ids.tolist() if not isinstance(v, (int, float))), ids[0])
        raise TypeError(f"ssu_ids must be positive integers, got {example!r}. Map labels to "
                        "integers first, e.g. pd.factorize(labels)[0] + 1")
    if not np.issubdtype(ids.dtype, np.integer):
        if not np.all(np.mod(ids, 1) == 0):
            raise TypeError("ssu_ids must be integers")
        ids = ids.astype(np.int64)
    if np.any(ids <= 0):
        raise ValueError("ssu_ids must be positive; 0 is reserved for background")
    return ids.astype(np.int64)


def _ssu_to_class(ssu_ids: np.ndarray, labels: Optional[Sequence[Label]]) -> Optional[Dict[int, Label]]:
    if labels is None:
        return None
    if len(labels) != len(ssu_ids):
        raise ValueError(f"got {len(labels)} labels for {len(ssu_ids)} regions")
    out: Dict[int, Label] = {}
    for sid, lab in zip(ssu_ids.tolist(), labels):
        if sid in out and out[sid] != lab:
            raise ValueError(f"SSU {sid} has regions with different labels: {out[sid]!r} and {lab!r}")
        out[sid] = lab
    return out


@dataclass(frozen=True)
class GroundTruth:
    """Ground-truth regions for one page. Build one with a ``from_*`` constructor.

    Every region belongs to a Structural Semantic Unit (SSU), the group of
    regions whose text belongs together. Several regions may share an SSU id.

    Attributes:
        image_size: ``(width, height)`` of the page's pixel frame.
        boxes: ``(K, 4)`` pixel ``[x, y, width, height]``, when the regions are boxes.
        shapes: Per-region masks or polygons, when they are not boxes.
        ssu_ids: ``(K,)`` positive SSU id per region (for boxes or shapes).
        ssu_map: A ready ``(H, W)`` map of SSU ids, 0 for background, as an
            alternative to regions.
        ssu_to_class: Optional class label per SSU, used by per-class MOTe.
    """

    image_size: ImageSize
    boxes: Optional[np.ndarray] = None
    shapes: Optional[List[Shape]] = None
    ssu_ids: Optional[np.ndarray] = None
    ssu_map: Optional[np.ndarray] = None
    ssu_to_class: Optional[Dict[int, Label]] = None

    def __post_init__(self) -> None:
        given = sum(x is not None for x in (self.boxes, self.shapes, self.ssu_map))
        if given != 1:
            raise ValueError("GroundTruth needs exactly one of boxes, shapes or ssu_map")
        if self.ssu_map is None:
            n = len(self.boxes) if self.boxes is not None else len(self.shapes)
            if self.ssu_ids is None or len(self.ssu_ids) != n:
                raise ValueError("ssu_ids must give one id per region")

    @property
    def is_boxes(self) -> bool:
        return self.boxes is not None

    def __repr__(self) -> str:
        if self.ssu_map is not None:
            return f"GroundTruth(ssu_map {self.ssu_map.shape}, image_size={self.image_size})"
        kind = "boxes" if self.is_boxes else "shapes"
        n_ssu = len(np.unique(self.ssu_ids))
        return f"GroundTruth({len(self.ssu_ids)} {kind} in {n_ssu} SSUs, image_size={self.image_size})"

    @classmethod
    def from_boxes(
        cls,
        boxes: Any,
        fmt: str,
        *,
        image_size: ImageSize,
        ssu_ids: Union[Sequence[int], str, None] = None,
        labels: Optional[Sequence[Label]] = None,
        normalized: bool = False,
    ) -> "GroundTruth":
        """Ground truth from an ``(K, 4)`` box array.

        Args:
            boxes: ``(K, 4)`` array-like.
            fmt: ``"xywh"``, ``"xyxy"`` or ``"cxcywh"``.
            image_size: ``(width, height)`` of the page.
            ssu_ids: SSU id per box (positive ints). Without it each box is its
                own SSU and a warning is given; pass ``"per_region"`` to choose
                that deliberately.
            labels: Optional class label per box. Boxes in one SSU must agree.
            normalized: Coordinates are fractions of the image size.
        """
        size = _check_image_size(image_size)
        xywh = boxes_to_xywh(boxes, fmt, normalized=normalized, image_size=size)
        ids = _resolve_ssu_ids(ssu_ids, len(xywh))
        return cls(image_size=size, boxes=xywh, ssu_ids=ids, ssu_to_class=_ssu_to_class(ids, labels))

    @classmethod
    def from_polygons(
        cls,
        polygons: Sequence[Any],
        *,
        image_size: ImageSize,
        ssu_ids: Union[Sequence[int], str, None] = None,
        labels: Optional[Sequence[Label]] = None,
        normalized: bool = False,
    ) -> "GroundTruth":
        """Ground truth from polygons, one per region (see :meth:`from_boxes`)."""
        size = _check_image_size(image_size)
        polys = [_as_polygon(p) for p in polygons]
        if normalized:
            polys = [p * np.array(size, dtype=np.float64) for p in polys]
        ids = _resolve_ssu_ids(ssu_ids, len(polys))
        return cls(
            image_size=size,
            shapes=[("polygons", [p]) for p in polys],
            ssu_ids=ids,
            ssu_to_class=_ssu_to_class(ids, labels),
        )

    @classmethod
    def from_ssu_map(
        cls,
        ssu_map: Any,
        *,
        ssu_to_class: Optional[Mapping[int, Label]] = None,
    ) -> "GroundTruth":
        """Ground truth from an ``(H, W)`` integer map of SSU ids, 0 for background.

        Use this for a panoptic-style label map. The map's own pixels are the
        frame, so ``image_size`` is its ``(width, height)``.
        """
        arr = _to_numpy(ssu_map)
        if arr.ndim != 2 or not np.issubdtype(arr.dtype, np.integer):
            raise ValueError("ssu_map must be a 2D integer array")
        if np.any(arr < 0):
            raise ValueError("ssu_map ids must be non-negative; 0 is background")
        return cls(
            image_size=(arr.shape[1], arr.shape[0]),
            ssu_map=arr.astype(np.int32, copy=False),
            ssu_to_class=dict(ssu_to_class) if ssu_to_class is not None else None,
        )

    @classmethod
    def from_char_table(cls, chars: Any, *, image_size: ImageSize) -> "GroundTruth":
        """Ground truth from a character table, the format of the bundled datasets.

        One row per character with columns ``char``, ``x``, ``y``, ``width``,
        ``height`` and ``ssu_id``, plus an optional ``ssu_class``. Each SSU's
        box is the extent of its characters. For the characters themselves,
        as CPE and the spatial CEV need, use :meth:`GroundTruthChars.from_char_table`.

        Args:
            chars: The character table, e.g. from
                :func:`~mote_error.dataset.load_limerick_example`.
            image_size: ``(width, height)`` of the page.
        """
        from mote_error.dataset import _boxes_from_chars

        size = _check_image_size(image_size)
        carry = ("ssu_class",) if "ssu_class" in chars.columns else ()
        boxes = _boxes_from_chars(chars, "ssu_id", carry=carry)
        xywh = np.array([[b["x"], b["y"], b["width"], b["height"]] for b in boxes]).reshape(-1, 4)
        ids = _resolve_ssu_ids([b["ssu_id"] for b in boxes], len(boxes))
        labels = [b["ssu_class"] for b in boxes] if carry else None
        return cls(
            image_size=size,
            boxes=xywh,
            ssu_ids=ids,
            ssu_to_class=_ssu_to_class(ids, labels),
        )

    @classmethod
    def from_coco(
        cls,
        coco: Any,
        *,
        image_id: Any = None,
        ssu_key: Optional[str] = None,
        use_segmentation: bool = False,
        image_size: Optional[ImageSize] = None,
    ) -> "GroundTruth":
        """Ground truth from a COCO dataset dict, or a path to its JSON file.

        Args:
            coco: COCO dataset with ``annotations`` (and ideally ``images``
                and ``categories``), or a path to one.
            image_id: Which image to take. Required when there is more than one.
            ssu_key: The annotation field holding each region's SSU id, looked
                up on the annotation and then in its ``attributes``. Without
                it each annotation is its own SSU and a warning is given.
            use_segmentation: Use ``segmentation`` (polygons or RLE) instead of ``bbox``.
            image_size: ``(width, height)``, if ``images`` does not record it.
        """
        anns, names, size = _coco_parts(coco, image_id)
        size = image_size if image_size is not None else size
        if size is None:
            raise ValueError("the COCO data does not record this image's size; pass image_size")
        size = _check_image_size(size)
        labels = [names.get(a.get("category_id"), a.get("category_id")) for a in anns]
        if ssu_key is None:
            ids = _resolve_ssu_ids(None, len(anns))
        else:
            ids = _resolve_ssu_ids([_coco_attr(a, ssu_key) for a in anns], len(anns))
        common = dict(image_size=size, ssu_ids=ids, ssu_to_class=_ssu_to_class(ids, labels))
        if use_segmentation:
            shapes = []
            for a in anns:
                shape = _coco_shape(a.get("segmentation"))
                if shape is None:
                    raise ValueError(f"annotation {a.get('id')!r} has no segmentation")
                shapes.append(shape)
            return cls(shapes=shapes, **common)
        boxes = np.array([a["bbox"] for a in anns], dtype=np.float64).reshape(-1, 4)
        return cls(boxes=boxes, **common)


# ---------------------------------------------------------------------------
# Ground-truth characters
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GroundTruthChars:
    """Ground-truth character positions for one page, for CPE and the spatial CEV.

    Each character is a point (its centre) tagged with the SSU it belongs to.
    Character positions are rare in real datasets, so this is separate from
    :class:`GroundTruth`: MOTe never needs it.

    Attributes:
        image_size: ``(width, height)`` of the page's pixel frame.
        chars: The characters, their centre points and SSU ids.
    """

    image_size: ImageSize
    chars: RegionChars = field(repr=False)

    def __len__(self) -> int:
        return len(self.chars.tokens)

    def __repr__(self) -> str:
        n_ssu = len(np.unique(self.chars.region_ids))
        return f"GroundTruthChars({len(self)} characters in {n_ssu} SSUs, image_size={self.image_size})"

    @property
    def text(self) -> str:
        """All characters concatenated. Their order is arbitrary, which the CEV ignores."""
        return "".join(self.chars.tokens.tolist())

    @classmethod
    def from_positions(
        cls,
        chars: Sequence[str],
        xs: Any,
        ys: Any,
        ssu_ids: Any,
        *,
        image_size: ImageSize,
    ) -> "GroundTruthChars":
        """Ground-truth characters from parallel arrays.

        Args:
            chars: One character per entry. Whole words also work, for
                word-level scores (``mode="word"``).
            xs: Each character's centre x, in pixels.
            ys: Each character's centre y, in pixels.
            ssu_ids: The SSU each character belongs to (positive ints).
            image_size: ``(width, height)`` of the page.
        """
        size = _check_image_size(image_size)
        tokens = np.asarray(list(chars), dtype=object)
        xs_ = np.rint(_to_numpy(xs).astype(float)).astype(int).reshape(-1)
        ys_ = np.rint(_to_numpy(ys).astype(float)).astype(int).reshape(-1)
        ids = _resolve_ssu_ids(ssu_ids, len(tokens))
        return cls(image_size=size, chars=RegionChars(tokens=tokens, xs=xs_, ys=ys_, region_ids=ids))

    @classmethod
    def from_char_table(cls, chars: Any, *, image_size: ImageSize) -> "GroundTruthChars":
        """Ground-truth characters from a character table, the format of the bundled datasets.

        One row per character with columns ``char``, ``x``, ``y``, ``width``,
        ``height`` (its box) and ``ssu_id``.
        """
        from mote_error.dataset import chars_to_region_chars

        return cls(image_size=_check_image_size(image_size), chars=chars_to_region_chars(chars))


__all__ = ["GroundTruth", "GroundTruthChars", "Predictions", "boxes_to_xywh", "BOX_FORMATS"]
