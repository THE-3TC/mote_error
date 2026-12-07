"""The top-level metrics: :func:`mote`, :func:`cpe` and :func:`cev`.

Each takes converted inputs (:class:`~mote_error.inputs.GroundTruth`,
:class:`~mote_error.inputs.GroundTruthChars`,
:class:`~mote_error.inputs.Predictions`, or plain OCR text) and handles
coordinate frames and rasterisation. For raw arrays and full control use
:mod:`mote_error.core`.

Which to use depends on the data you have:

- **Regions only** (the usual case): :func:`mote` for the layout, and
  :func:`cev` with page or per-region text for the OCR pipeline.
- **Character positions as well**: :func:`cpe` for the exact character cost
  of the layout, and :func:`cev` with :class:`GroundTruthChars` for the full
  four-component CEV.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

from mote_error import character as _character
from mote_error import layout as _layout
from mote_error import ocr as _ocr
from mote_error.adapters import compute_canvas
from mote_error.class_metrics import mote_class as _mote_class
from mote_error.inputs import (
    GroundTruth,
    GroundTruthChars,
    ImageSize,
    Predictions,
    _paint_box,
    _rasterise,
)
from mote_error.types import (
    CDDDecomposition,
    ClassMOTeResult,
    CPEResult,
    GTBoxes,
    MaskInstance,
    MOTeComponents,
    RegionChars,
    RegionPixels,
    SpACERDecomposition,
)


# ---------------------------------------------------------------------------
# Helpful errors for unconverted inputs
# ---------------------------------------------------------------------------


def _pred_hint(obj: Any) -> str:
    """Name the converter for an object that is not a Predictions."""
    mod = type(obj).__module__ or ""
    name = type(obj).__name__
    if mod.startswith("ultralytics") or (isinstance(obj, list) and obj and
                                          type(obj[0]).__module__.startswith("ultralytics")):
        return "Predictions.from_ultralytics(results[0]), one Results object per page"
    if isinstance(obj, dict):
        if {"boxes", "scores", "labels"} <= obj.keys():
            return "Predictions.from_hf_detection(result)"
        if "segmentation" in obj and "segments_info" in obj:
            return ("Predictions.from_hf_panoptic_seg(result) or "
                    "Predictions.from_hf_instance_seg(result)")
        if "annotations" in obj:
            return "Predictions.from_coco(coco, image_id=...)"
    if isinstance(obj, (list, tuple)) and obj:
        first = obj[0]
        if isinstance(first, MaskInstance):
            return "Predictions.from_masks(mask_instances)"
        if isinstance(first, dict) and "bbox" in first:
            return "Predictions.from_coco(results, image_id=...)"
        if isinstance(first, dict) and {"x", "y", "width", "height"} <= first.keys():
            return ("Predictions.from_boxes([[b['x'], b['y'], b['width'], b['height']] "
                    "for b in boxes], fmt='xywh')")
    if isinstance(obj, str) and obj.endswith(".txt"):
        return "Predictions.from_yolo_txt(path, image_size=(width, height))"
    if isinstance(obj, str) and obj.endswith(".json"):
        return "Predictions.from_coco(path, image_id=...)"
    shape = getattr(obj, "shape", None)
    if shape is not None:
        if len(shape) == 2 and shape[-1] == 4:
            return ("Predictions.from_boxes(boxes, fmt=...), with fmt 'xywh', 'xyxy' or "
                    "'cxcywh' (and normalized=True if the values are fractions)")
        if len(shape) == 3:
            return "Predictions.from_masks(masks)"
    return f"one of the Predictions.from_* constructors (got {mod}.{name})"


def _gt_hint(obj: Any) -> str:
    """Name the converter for an object that is not a GroundTruth."""
    if isinstance(obj, GroundTruthChars):
        return ("GroundTruth.from_char_table(...) for regions; GroundTruthChars "
                "is for cpe() and cev()")
    if type(obj).__name__ == "DataFrame" and "ssu_id" in getattr(obj, "columns", ()):
        return "GroundTruth.from_char_table(chars, image_size=(width, height))"
    if isinstance(obj, dict) and "annotations" in obj:
        return "GroundTruth.from_coco(coco, image_id=..., ssu_key=...)"
    if isinstance(obj, GTBoxes):
        return ("GroundTruth.from_boxes(gt.boxes, fmt='xywh', ssu_ids=gt.ssu_ids, "
                "image_size=(gt.image_width, gt.image_height))")
    if isinstance(obj, str) and obj.endswith(".json"):
        return "GroundTruth.from_coco(path, image_id=..., ssu_key=...)"
    shape = getattr(obj, "shape", None)
    if shape is not None:
        if len(shape) == 2 and shape[-1] == 4:
            return "GroundTruth.from_boxes(boxes, fmt=..., image_size=(width, height), ssu_ids=...)"
        if len(shape) == 2:
            return "GroundTruth.from_ssu_map(ssu_map)"
    if isinstance(obj, (list, tuple)) and obj and isinstance(obj[0], dict) and "ssu_id" in obj[0]:
        return ("GroundTruth.from_boxes([[b['x'], b['y'], b['width'], b['height']] for b in boxes], "
                "fmt='xywh', ssu_ids=[b['ssu_id'] for b in boxes], image_size=(width, height))")
    return f"one of the GroundTruth.from_* constructors (got {type(obj).__name__})"


def _chars_hint(obj: Any) -> str:
    if type(obj).__name__ == "DataFrame":
        return "GroundTruthChars.from_char_table(chars, image_size=(width, height))"
    return "GroundTruthChars.from_positions(chars, xs, ys, ssu_ids, image_size=(width, height))"


def _check_preds(preds: Any) -> None:
    if not isinstance(preds, Predictions):
        raise TypeError(f"preds must be a Predictions. Convert it first with {_pred_hint(preds)}")


# ---------------------------------------------------------------------------
# Frames and rasters
# ---------------------------------------------------------------------------


def _pred_frame(preds: Predictions, size: ImageSize) -> ImageSize:
    """The pixel frame the predictions' coordinates are in (the GT's if unrecorded)."""
    return preds.image_size if preds.image_size is not None else size


def _pred_boxes_in(preds: Predictions, size: ImageSize) -> np.ndarray:
    """Prediction boxes rescaled into the ``size`` frame."""
    pw, ph = _pred_frame(preds, size)
    gw, gh = size
    return preds.boxes * np.array([gw / pw, gh / ph, gw / pw, gh / ph])


def _gt_map(gt: GroundTruth, canvas: ImageSize) -> np.ndarray:
    cw, ch = canvas
    if gt.ssu_map is not None:
        if gt.ssu_map.shape == (ch, cw):
            return gt.ssu_map
        return np.array(Image.fromarray(gt.ssu_map).resize((cw, ch), Image.NEAREST)).astype(np.int32)
    out = np.zeros((ch, cw), dtype=np.int32)
    sx, sy = cw / gt.image_size[0], ch / gt.image_size[1]
    if gt.boxes is not None:
        for box, sid in zip(gt.boxes, gt.ssu_ids):
            _paint_box(out, box, sx, sy, int(sid))
    else:  # first write wins, as for boxes
        for shape, sid in zip(gt.shapes, gt.ssu_ids):
            m = _rasterise(shape, gt.image_size, canvas) & (out == 0)
            out[m] = int(sid)
    return out


def _pred_masks(preds: Predictions, size: ImageSize, canvas: ImageSize) -> List[MaskInstance]:
    """Rasterise predictions onto a canvas; ``size`` is the frame assumed if unrecorded."""
    cw, ch = canvas
    src = _pred_frame(preds, size)
    labels = preds.labels or [None] * len(preds)
    scores = preds.scores if preds.scores is not None else [None] * len(preds)
    out: List[MaskInstance] = []
    for i in range(len(preds)):
        if preds.boxes is not None:
            m = np.zeros((ch, cw), dtype=bool)
            _paint_box(m, preds.boxes[i], cw / src[0], ch / src[1], True)
        else:
            m = _rasterise(preds.shapes[i], src, canvas)
        out.append(MaskInstance(mask=m, label=labels[i],
                                score=None if scores[i] is None else float(scores[i]), pred_id=i))
    return out


def _region_pixels(masks: List[MaskInstance]) -> RegionPixels:
    ids, xs, ys = [], [], []
    for i, inst in enumerate(masks):
        yy, xx = np.nonzero(inst.mask)
        ids.append(np.full(len(xx), i, dtype=np.int64))
        xs.append(xx.astype(np.int64))
        ys.append(yy.astype(np.int64))
    if not ids:
        empty = np.zeros(0, dtype=np.int64)
        return RegionPixels(region_ids=empty, xs=empty, ys=empty)
    return RegionPixels(region_ids=np.concatenate(ids), xs=np.concatenate(xs), ys=np.concatenate(ys))


def _chars_and_regions(
    gt_chars: GroundTruthChars, preds: Predictions, max_canvas: int
) -> Tuple[RegionChars, Union[np.ndarray, RegionPixels]]:
    """Characters and predicted regions in one frame, for the spatial joins.

    Boxes are rescaled into the characters' frame and joined analytically.
    Other shapes are rasterised, and the characters scaled onto that canvas.
    """
    size = gt_chars.image_size
    if preds.is_boxes:
        return gt_chars.chars, _pred_boxes_in(preds, size)
    canvas = compute_canvas(*size, max_dim=max_canvas)
    sx, sy = canvas[0] / size[0], canvas[1] / size[1]
    c = gt_chars.chars
    scaled = replace(c, xs=np.floor(c.xs * sx).astype(int), ys=np.floor(c.ys * sy).astype(int))
    return scaled, _region_pixels(_pred_masks(preds, size, canvas))


# ---------------------------------------------------------------------------
# MOTe
# ---------------------------------------------------------------------------


@dataclass
class MOTeResult:
    """The MOTe error of one page, from :func:`mote`.

    Attributes:
        components: The MOTe error and its parts as a named tuple, which
            unpacks as ``mote, missing, overlap, trespass, excess``.
        per_class: Class-level MOTe, when ``per_class=True`` was requested.
        route: ``"boxes"`` for the analytic route, ``"masks"`` for the raster route.
        canvas_size: ``(width, height)`` of the raster canvas, or None until
            something has been rasterised.
    """

    components: MOTeComponents
    per_class: Optional[ClassMOTeResult] = None
    route: str = "boxes"
    canvas_size: Optional[ImageSize] = None
    _gt: GroundTruth = field(default=None, repr=False)  # type: ignore[assignment]
    _preds: Predictions = field(default=None, repr=False)  # type: ignore[assignment]
    _max_canvas: int = field(default=2000, repr=False)
    _rasters: Optional[Tuple[np.ndarray, List[MaskInstance]]] = field(default=None, repr=False)

    @property
    def mote(self) -> float:
        return self.components.mote

    @property
    def missing(self) -> float:
        return self.components.missing

    @property
    def overlap(self) -> float:
        return self.components.overlap

    @property
    def trespass(self) -> float:
        return self.components.trespass

    @property
    def excess(self) -> float:
        return self.components.excess

    def __str__(self) -> str:
        c = self.components
        return (f"MOTe={c.mote:.3f}  (Missing={c.missing:.3f}  Overlap={c.overlap:.3f}  "
                f"Trespass={c.trespass:.3f})  Excess={c.excess:.3f}")

    def as_dict(self) -> Dict[str, float]:
        """Flat scores, convenient for ``pd.DataFrame([r.as_dict() for r in results])``."""
        return dict(self.components._asdict())

    def rasters(self) -> Tuple[np.ndarray, List[MaskInstance]]:
        """The SSU map and prediction masks on the canvas, built on first use."""
        if self._rasters is None:
            gt = self._gt
            if gt.ssu_map is not None:
                canvas = gt.image_size
            else:
                canvas = compute_canvas(*gt.image_size, max_dim=self._max_canvas)
            self.canvas_size = canvas
            self._rasters = (_gt_map(gt, canvas), _pred_masks(self._preds, gt.image_size, canvas))
        return self._rasters

    def plot(self, image: Optional[np.ndarray] = None, ax: Any = None, show_missing: bool = True) -> Any:
        """Draw the MOTe pixel states (Covered, Missing, Overlap, Trespass, Excess).

        Args:
            image: The page image, at any resolution; it is resized to the
                canvas. A blank page is used when omitted.
            ax: Matplotlib axes to draw into; a new figure is made when omitted.
            show_missing: Draw uncovered ground truth in grey.

        Returns:
            The figure when ``ax`` is None, otherwise the legend handles.
        """
        from mote_error.visualisation import compute_mote_masks, visualize_mote_states

        gt_map, preds = self.rasters()
        h, w = gt_map.shape
        if image is None:
            img = np.full((h, w, 3), 255, dtype=np.uint8)
        else:
            img = np.asarray(image)
            if img.shape[:2] != (h, w):
                img = np.array(Image.fromarray(img).resize((w, h), Image.BILINEAR))
        return visualize_mote_states(img, compute_mote_masks(gt_map, preds), ax=ax,
                                     show_missing=show_missing)


def mote(
    gt: GroundTruth,
    preds: Predictions,
    *,
    per_class: bool = False,
    max_canvas: int = 2000,
) -> MOTeResult:
    """The MOTe error of one page's predicted layout.

    When both sides are boxes MOTe is computed exactly, with no raster.
    Otherwise both are drawn onto a shared canvas.

    Args:
        gt: Ground truth, built with a ``GroundTruth.from_*`` constructor.
        preds: Predictions, built with a ``Predictions.from_*`` constructor.
        per_class: Also compute class-level MOTe. Needs class labels on both
            sides, and always rasterises.
        max_canvas: Longest side, in pixels, of the raster canvas. Larger is
            more precise and slower.

    Returns:
        A :class:`MOTeResult`. ``print`` it for a summary, read ``.mote``,
        ``.missing`` and so on, or call ``.plot(image)``.

    Example:
        >>> gt = GroundTruth.from_coco("gt.json", image_id=3, ssu_key="ssu_id")
        >>> preds = Predictions.from_ultralytics(model.predict(img)[0])
        >>> print(mote(gt, preds))
    """
    if not isinstance(gt, GroundTruth):
        raise TypeError(f"gt must be a GroundTruth. Convert it first with {_gt_hint(gt)}")
    _check_preds(preds)

    result = MOTeResult(components=None, _gt=gt, _preds=preds,  # type: ignore[arg-type]
                        _max_canvas=max_canvas)

    if gt.is_boxes and preds.is_boxes:
        gt_boxes = GTBoxes(boxes=gt.boxes, ssu_ids=gt.ssu_ids,
                           image_width=float(gt.image_size[0]), image_height=float(gt.image_size[1]))
        result.components = _layout.mote(gt_boxes, _pred_boxes_in(preds, gt.image_size))
        result.route = "boxes"
    else:
        gt_map, masks = result.rasters()
        result.components = _layout.mote(gt_map, masks)
        result.route = "masks"

    if per_class:
        if gt.ssu_to_class is None:
            raise ValueError("per_class=True needs class labels on the ground truth")
        if preds.labels is None:
            raise ValueError("per_class=True needs class labels on the predictions")
        gt_map, masks = result.rasters()
        result.per_class = _mote_class(gt_map, gt.ssu_to_class, masks)

    return result


# ---------------------------------------------------------------------------
# CPE
# ---------------------------------------------------------------------------


def cpe(gt_chars: GroundTruthChars, preds: Predictions, *, max_canvas: int = 2000) -> CPEResult:
    """The Character Parsing Error of one page's predicted layout.

    Assumes perfect OCR and counts what the layout alone does to the
    characters: each one is emitted once per prediction containing it, and
    each emission is ``correct``, ``overlap``, ``trespass`` or
    ``overlap_trespass``; characters never emitted are ``missing``.

    Args:
        gt_chars: Character positions, built with a ``GroundTruthChars.from_*`` constructor.
        preds: Predictions, built with a ``Predictions.from_*`` constructor.
        max_canvas: Longest side of the raster canvas, used only when the
            predictions are not boxes.

    Returns:
        A :class:`~mote_error.types.CPEResult`: ``.page`` for the page's
        counts and rates, ``.ranked()`` for its worst SSUs.
    """
    if not isinstance(gt_chars, GroundTruthChars):
        raise TypeError(f"gt_chars must be a GroundTruthChars. Convert it first with "
                        f"{_chars_hint(gt_chars)}")
    _check_preds(preds)
    chars, regions = _chars_and_regions(gt_chars, preds, max_canvas)
    return _character.cpe(chars, regions)


# ---------------------------------------------------------------------------
# CEV
# ---------------------------------------------------------------------------

_COMPONENTS = ("d_pars", "d_ocr", "d_int", "d_total")


@dataclass(frozen=True)
class CEVResult:
    """The Character Error Vector of one page, from :func:`cev`.

    Both instantiations are computed from the same inputs. Components whose
    inputs were not given are None.

    Attributes:
        spacer: SpACER components, macro (page level) and micro (per SSU).
        cdd: CDD components (Jensen–Shannon distance between character
            distributions).
        spatial: Whether character positions were used, which gives
            ``d_pars`` and ``d_int``.
    """

    spacer: SpACERDecomposition
    cdd: CDDDecomposition
    spatial: bool

    @property
    def d_pars(self) -> Optional[float]:
        return self.spacer.d_pars_macro

    @property
    def d_ocr(self) -> Optional[float]:
        return self.spacer.d_ocr_macro

    @property
    def d_int(self) -> Optional[float]:
        return self.spacer.d_int_macro

    @property
    def d_total(self) -> Optional[float]:
        return self.spacer.d_total_macro

    def __str__(self) -> str:
        parts = [f"{n}={getattr(self, n):.3f}" for n in _COMPONENTS if getattr(self, n) is not None]
        return "SpACER  " + "  ".join(parts) if parts else "SpACER  (no components)"

    def as_dict(self) -> Dict[str, Optional[float]]:
        """Flat scores: ``spacer_<component>``, ``spacer_<component>_micro`` and ``cdd_<component>``."""
        out: Dict[str, Optional[float]] = {}
        for n in _COMPONENTS:
            out[f"spacer_{n}"] = getattr(self.spacer, f"{n}_macro")
            out[f"spacer_{n}_micro"] = getattr(self.spacer, f"{n}_micro")
        for n in _COMPONENTS:
            out[f"cdd_{n}"] = getattr(self.cdd, n)
        return out


_WS = re.compile(r"\s+")

TextInput = Union[str, Sequence[str]]


def _clean(text: str, mode: str, ignore_whitespace: bool) -> str:
    return _WS.sub("", text) if ignore_whitespace and mode == "char" else text


def _as_texts(value: TextInput, name: str) -> List[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        raise TypeError(f"{name} must be a string or a list of strings, not a dict")
    texts = list(value)
    if not all(isinstance(t, str) for t in texts):
        raise TypeError(f"{name} must be a string or a list of strings")
    return texts


def _join(texts: List[str], mode: str) -> str:
    return ("" if mode == "char" else " ").join(texts)


def cev(
    gt: Union[str, Sequence[str], GroundTruthChars],
    ocr: TextInput,
    *,
    ocr_on_gt: Union[TextInput, Mapping[int, str], None] = None,
    preds: Optional[Predictions] = None,
    mode: str = "char",
    ignore_whitespace: bool = True,
    max_canvas: int = 2000,
) -> CEVResult:
    """The Character Error Vector of one page's OCR pipeline.

    The CEV compares bags of characters, so reading order never matters. Its
    components separate the stages: ``d_ocr`` is OCR error with perfect
    regions, ``d_total`` is the whole pipeline, and with character positions
    ``d_pars`` and ``d_int`` isolate the layout and the interaction.

    Two routes, chosen by ``gt``:

    **Text** (``gt`` is a string or a list of strings): the usual case.

    - ``gt``: the page's text, or one string per GT region (SSU).
    - ``ocr``: OCR of the predicted regions; one string, or one per region.
    - ``ocr_on_gt``: optional OCR of the GT regions, shaped like ``gt``.

    Gives ``d_total`` and, with ``ocr_on_gt``, ``d_ocr``. Their ratio
    ``d_ocr / d_total`` shows whether OCR or layout dominates. ``d_ocr`` has
    a micro score when ``gt`` and ``ocr_on_gt`` are per-region lists.

    **Spatial** (``gt`` is a :class:`GroundTruthChars`): all four components.

    - ``ocr``: one string per predicted region, in the order of ``preds``.
    - ``preds``: required, to place each region against the characters.
    - ``ocr_on_gt``: optional dict of SSU id to the OCR of that SSU.

    Args:
        gt: Ground-truth text, or character positions.
        ocr: OCR output on the predicted regions.
        ocr_on_gt: OCR output on the ground-truth regions.
        preds: The predicted regions ``ocr`` was read from. Required for the
            spatial route; with the text route it only checks that ``ocr``
            has one string per region.
        mode: ``"char"`` or ``"word"`` (SpAWER, the word-level variant).
        ignore_whitespace: In ``"char"`` mode, drop spaces and line breaks
            before counting (default True). Layout whitespace is rarely
            meaningful and character tables do not record it.
        max_canvas: Longest side of the raster canvas, used only on the
            spatial route when the predictions are not boxes.

    Returns:
        A :class:`CEVResult`. ``.d_ocr``, ``.d_total`` and so on give the
        SpACER macro scores; ``.spacer`` and ``.cdd`` hold everything.
    """
    if mode not in ("char", "word"):
        raise ValueError(f"mode must be 'char' or 'word', got {mode!r}")
    if preds is not None:
        _check_preds(preds)
    if isinstance(gt, GroundTruthChars):
        return _cev_spatial(gt, ocr, ocr_on_gt, preds, mode, ignore_whitespace, max_canvas)
    if isinstance(gt, (str, list, tuple)):
        return _cev_text(gt, ocr, ocr_on_gt, preds, mode, ignore_whitespace)
    if type(gt).__name__ == "DataFrame":
        raise TypeError("gt is a DataFrame. For character positions use "
                        "GroundTruthChars.from_char_table(chars, image_size=...); for text, "
                        "pass the page text (e.g. reconstruct_text(chars))")
    raise TypeError("gt must be the ground-truth text (a string or a list of per-region "
                    f"strings) or a GroundTruthChars, got {type(gt).__name__}")


def _cev_text(
    gt: TextInput,
    ocr: TextInput,
    ocr_on_gt: Any,
    preds: Optional[Predictions],
    mode: str,
    ignore_whitespace: bool,
) -> CEVResult:
    clean = lambda ts: [_clean(t, mode, ignore_whitespace) for t in ts]  # noqa: E731
    per_region = not isinstance(gt, str)
    q = clean(_as_texts(gt, "gt"))
    s = clean(_as_texts(ocr, "ocr"))
    if preds is not None and not isinstance(ocr, str) and len(s) != len(preds):
        raise ValueError(f"ocr has {len(s)} strings but preds has {len(preds)} regions; "
                         "give one string per predicted region, in the same order")

    s_star = None
    if ocr_on_gt is not None:
        s_star = clean(_as_texts(ocr_on_gt, "ocr_on_gt"))
        if per_region and len(s_star) != len(q):
            raise ValueError(f"ocr_on_gt has {len(s_star)} strings but gt has {len(q)} regions; "
                             "give one string per GT region, in the same order")
        if not per_region:
            s_star = [_join(s_star, mode)]

    q_page, s_page = _join(q, mode), _join(s, mode)
    total = _ocr.spacer_decomp({"gt": q_page, "total": s_page}, mode=mode)
    ocr_dec = _ocr.spacer_decomp({"gt": q, "ocr": s_star}, mode=mode) if s_star is not None else None

    spacer = SpACERDecomposition(
        d_pars_macro=None, d_pars_micro=None,
        d_ocr_macro=ocr_dec.d_ocr_macro if ocr_dec else None,
        d_ocr_micro=ocr_dec.d_ocr_micro if ocr_dec and per_region else None,
        d_int_macro=None, d_int_micro=None,
        d_total_macro=total.d_total_macro,
        d_total_micro=None,  # GT and predicted regions are not paired without positions
    )
    bags = {"gt": q_page, "total": s_page}
    if s_star is not None:
        bags["ocr"] = _join(s_star, mode)
    return CEVResult(spacer=spacer, cdd=_ocr.cdd_decomp(bags, mode=mode), spatial=False)


def _cev_spatial(
    gt_chars: GroundTruthChars,
    ocr: TextInput,
    ocr_on_gt: Any,
    preds: Optional[Predictions],
    mode: str,
    ignore_whitespace: bool,
    max_canvas: int,
) -> CEVResult:
    from mote_error._distributions import build_R_spatial

    if preds is None:
        raise ValueError("the spatial CEV needs preds, the regions the OCR was read from")
    if isinstance(ocr, str):
        raise TypeError("with character positions, ocr must be one string per predicted "
                        "region (in the order of preds), not a single page string")
    texts = [_clean(t, mode, ignore_whitespace) for t in _as_texts(ocr, "ocr")]
    if len(texts) != len(preds):
        raise ValueError(f"ocr has {len(texts)} strings but preds has {len(preds)} regions")

    gt_ocr: Dict[int, str] = {}
    if ocr_on_gt is not None:
        if not isinstance(ocr_on_gt, Mapping):
            raise TypeError("with character positions, ocr_on_gt must be a dict of SSU id to "
                            "the OCR text of that SSU")
        known = set(gt_chars.chars.region_ids.tolist())
        unknown = set(ocr_on_gt) - known
        if unknown:
            raise ValueError(f"ocr_on_gt has SSU ids not in gt: {sorted(unknown)[:5]}")
        gt_ocr = {int(k): _clean(v, mode, ignore_whitespace) for k, v in ocr_on_gt.items()}

    chars, regions = _chars_and_regions(gt_chars, preds, max_canvas)
    if ignore_whitespace and mode == "char":
        keep = np.array([not str(t).isspace() for t in chars.tokens.tolist()], dtype=bool)
        if not keep.all():
            chars = RegionChars(tokens=chars.tokens[keep], xs=chars.xs[keep],
                                ys=chars.ys[keep], region_ids=chars.region_ids[keep])
    parse_ocr = dict(enumerate(texts))

    spacer = _ocr.spacer_decomp_spatial(chars, regions, gt_ocr, parse_ocr, mode=mode)

    q = Counter(chars.tokens.tolist())
    r, _ = build_R_spatial(chars, regions)
    bags: Dict[str, Counter] = {"gt": q, "parsing": r,
                                "total": _ocr.text_to_counter(list(parse_ocr.values()), mode)}
    if gt_ocr:
        bags["ocr"] = _ocr.text_to_counter(list(gt_ocr.values()), mode)
    return CEVResult(spacer=spacer, cdd=_ocr.cdd_decomp(bags, mode=mode), spatial=True)


@dataclass(frozen=True)
class PageCoverageResult:
    """How much of a page a parse covers, from :func:`page_coverage`.

    Attributes:
        coverage: Share of the page inside at least one predicted region.
        overlap: Share of the page covered by a second (or third, ...)
            region, as MOTe counts Overlap.
    """

    coverage: float
    overlap: float

    def __str__(self) -> str:
        return f"Coverage={self.coverage:.3f}  Overlap={self.overlap:.3f}"

    def as_dict(self) -> Dict[str, float]:
        """Flat scores, convenient for ``pd.DataFrame([r.as_dict() for r in results])``."""
        return {"coverage": self.coverage, "overlap": self.overlap}


def page_coverage(
    preds: Predictions,
    image_size: Optional[Tuple[int, int]] = None,
    *,
    max_canvas: int = 2000,
) -> PageCoverageResult:
    """How much of the page a parse covers, and how much twice: no ground truth needed.

    A sanity check for large digitisation runs, where most pages have no
    ground truth: pages whose coverage is far from the rest, or with any
    overlap, are worth a look. The whole page is treated as one region of
    ground truth, so:

    - **Coverage** is the share of the page inside a predicted region. It
      can never reach 1, as margins and gutters hold no text, so compare it
      between pages of one kind rather than read it on its own.
    - **Overlap** is the share of the page covered more than once, as in
      MOTe. It is usually 0 for a good parse.

    MOTe's Trespass and Excess need ground truth, so are not given.

    Args:
        preds: One page's predicted regions.
        image_size: ``(width, height)`` of the page; defaults to
            ``preds.image_size``.
        max_canvas: As for :func:`mote`, when the regions are not boxes.

    Returns:
        A :class:`PageCoverageResult`.
    """
    _check_preds(preds)
    size = image_size if image_size is not None else preds.image_size
    if size is None:
        raise ValueError("pass image_size=(width, height): these predictions do not record it")
    w, h = int(size[0]), int(size[1])
    whole_page = GroundTruth.from_boxes([[0, 0, w, h]], "xywh", image_size=(w, h), ssu_ids="per_region")
    c = mote(whole_page, preds, max_canvas=max_canvas).components
    return PageCoverageResult(coverage=1.0 - c.missing, overlap=c.overlap)


__all__ = ["mote", "cpe", "cev", "page_coverage", "MOTeResult", "CEVResult", "PageCoverageResult"]
