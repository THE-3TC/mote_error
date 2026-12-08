"""Shared type definitions used across the mote_error package."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, NamedTuple, Optional, Tuple, Union

import numpy as np


Label = Union[str, int]


class MOTeComponents(NamedTuple):
    """Result of :func:`~mote_error.layout.mote`.

    A ``NamedTuple``, so it unpacks positionally
    (``mote, M, O, T, E = mote(...)``) as well as by attribute.

    Attributes:
        mote: Weighted MOTe error ``w_M*M + w_O*O + w_T*T``. 0 is a perfect
            parse, 1 means no predictions; values above 1 are possible.
        missing: Missing ``M = 1 - Coverage``, in ``[0, 1]``.
        overlap: Overlap ``O``, in ``[0, inf)``.
        trespass: Trespass ``T``, in ``[0, inf)``.
        excess: Support metric Excess ``e``, in ``[0, 1]``; not part of ``mote``.
    """

    mote: float
    missing: float
    overlap: float
    trespass: float
    excess: float


@dataclass(frozen=True)
class MaskInstance:
    """A single prediction represented as a binary mask with optional metadata.

    Attributes:
        mask: A 2D boolean numpy array where ``True`` pixels indicate the
            predicted region.
        label: Optional class label for the prediction (string or integer).
        score: Optional confidence score for the prediction.
        pred_id: Optional integer identifier for the prediction.
    """

    mask: np.ndarray
    label: Optional[Label] = None
    score: Optional[float] = None
    pred_id: Optional[int] = None


@dataclass(frozen=True)
class TokenPositions:
    """GT token positions (characters or words) with pixel midpoints.

    tokens, xs, and ys are parallel arrays of length N. Tokens can be single
    characters (for CDD/SpACER) or word strings (for SpAWER) — the spatial
    logic is identical in both cases.

    Attributes:
        tokens: 1D array of token strings (characters or words).
        xs:     1D integer array of x pixel coordinates (column index).
        ys:     1D integer array of y pixel coordinates (row index).
    """

    tokens: np.ndarray  # shape (N,) dtype object
    xs: np.ndarray      # shape (N,) dtype int
    ys: np.ndarray      # shape (N,) dtype int

    def __post_init__(self) -> None:
        if not (self.tokens.ndim == self.xs.ndim == self.ys.ndim == 1):
            raise ValueError("tokens, xs, ys must be 1D arrays")
        if not (len(self.tokens) == len(self.xs) == len(self.ys)):
            raise ValueError("tokens, xs, ys must have the same length")


@dataclass(frozen=True)
class RegionChars:
    """GT characters with pixel midpoints and GT region membership.

    All arrays are parallel, length N (one entry per character).

    Attributes:
        tokens:     1D array of token strings (characters or words).
        xs:         1D integer array of x pixel coordinates.
        ys:         1D integer array of y pixel coordinates.
        region_ids: 1D integer array of GT region ids.
    """

    tokens:     np.ndarray  # shape (N,) dtype object
    xs:         np.ndarray  # shape (N,) dtype int
    ys:         np.ndarray  # shape (N,) dtype int
    region_ids: np.ndarray  # shape (N,) dtype int

    def __post_init__(self) -> None:
        if not (self.tokens.ndim == self.xs.ndim == self.ys.ndim == self.region_ids.ndim == 1):
            raise ValueError("tokens, xs, ys, region_ids must be 1D arrays")
        if not (len(self.tokens) == len(self.xs) == len(self.ys) == len(self.region_ids)):
            raise ValueError("tokens, xs, ys, region_ids must have the same length")


@dataclass(frozen=True)
class RegionPixels:
    """Pixel membership for predicted regions.

    Encodes which pixels belong to each predicted region. One row per pixel
    in each predicted region; overlapping regions produce duplicate (x, y)
    pairs with different region_ids, encoding the overlap naturally.

    Attributes:
        region_ids: 1D integer array of predicted region ids.
        xs:         1D integer array of x pixel coordinates.
        ys:         1D integer array of y pixel coordinates.
    """

    region_ids: np.ndarray  # shape (M,) dtype int
    xs:         np.ndarray  # shape (M,) dtype int
    ys:         np.ndarray  # shape (M,) dtype int

    def __post_init__(self) -> None:
        if not (self.region_ids.ndim == self.xs.ndim == self.ys.ndim == 1):
            raise ValueError("region_ids, xs, ys must be 1D arrays")
        if not (len(self.region_ids) == len(self.xs) == len(self.ys)):
            raise ValueError("region_ids, xs, ys must have the same length")


@dataclass(frozen=True)
class GTBoxes:
    """Ground-truth SSU boxes for the analytic bounding-box MOTe fast path.

    Used as the ``gt`` argument to :func:`~mote_error.layout.mote` when
    ground truth is available as boxes rather than a rasterized pixel map.
    Bundles image extent alongside the boxes because ``excess``'s
    background-area denominator needs it, and pure box coordinates carry no
    information about the true canvas size (mask mode gets this for free
    from ``gt_ssu_map.shape``).

    Attributes:
        boxes: (K, 4) float array of GT boxes in [x, y, width, height]
            format, in the same coordinate frame as `image_width`/`image_height`.
        ssu_ids: (K,) int array of GT SSU ids, parallel to `boxes`. 0 is
            reserved for background and must not appear here. Ties for
            overlapping GT boxes are broken by array order (index 0 wins),
            mirroring boxes_to_gt_ssu_map's first-write-wins semantics for a
            box list processed in the same order.
        image_width: Width of the full image/canvas the boxes are defined in.
        image_height: Height of the full image/canvas the boxes are defined in.
    """

    boxes: np.ndarray       # shape (K, 4) dtype float
    ssu_ids: np.ndarray     # shape (K,) dtype int
    image_width: float
    image_height: float

    def __post_init__(self) -> None:
        if self.boxes.ndim != 2 or self.boxes.shape[1] != 4:
            raise ValueError("boxes must be a (K, 4) array of [x, y, width, height]")
        if self.ssu_ids.ndim != 1:
            raise ValueError("ssu_ids must be a 1D array")
        if len(self.boxes) != len(self.ssu_ids):
            raise ValueError("boxes and ssu_ids must have the same length")
        if not np.issubdtype(self.ssu_ids.dtype, np.integer):
            raise TypeError("ssu_ids must be an integer array")
        if self.ssu_ids.size and np.any(self.ssu_ids <= 0):
            raise ValueError("ssu_ids must be positive; 0 is reserved for background")
        if self.image_width <= 0 or self.image_height <= 0:
            raise ValueError("image_width and image_height must be positive")


@dataclass(frozen=True)
class CDDDecomposition:
    """Four-way CDD decomposition result.

    Values are produced by a pluggable metric function (default: sqrt-JSD).
    Any component whose required keys were absent from the input dict is None.

    Valid at both character and word level depending on which TokenPositions
    and token lists were used to build the input distributions.

    Attributes:
        d_pars:  metric(R, Q) — parsing error.
        d_ocr:   metric(S*, Q) — OCR error on GT regions.
        d_int:   metric(S, R)  — interaction error.
        d_total: metric(S, Q)  — total end-to-end error.
    """

    d_pars: Optional[float]
    d_ocr: Optional[float]
    d_int: Optional[float]
    d_total: Optional[float]


@dataclass(frozen=True)
class SpACERUnit:
    """SpACER counts of one GT unit, such as an SSU.

    Kept as counts so that units can be pooled over a page or a dataset with
    :func:`~mote_error.ocr.pool_spacer`.

    Attributes:
        E_hat: L1 norm of the unit's token count differences.
        D:     Net deletions, max(0, ref - pred).
        I:     Net insertions, max(0, pred - ref).
        C:     GT token count of the unit. 0 for the unassigned unit.
    """

    E_hat: float
    D: float
    I: float
    C: float

    @property
    def spacer(self) -> Optional[float]:
        """SpACER of this unit alone, or None if it has no GT tokens."""
        return (self.E_hat + self.D + self.I) / (2.0 * self.C) if self.C else None


@dataclass(frozen=True)
class SpACERDecomposition:
    """Four-way SpACER decomposition result with macro and micro variants.

    Macro scores treat the page as one unit. Micro scores compute E_hat, D and
    I per GT unit and pool them over the page, so errors in different units
    cannot cancel.

    Any component whose required keys were absent from the input dict is None.

    Keys map to distributions as follows:
        "gt"      -> Q  (full ground truth)
        "parsing" -> R  (GT tokens captured by the parser)
        "ocr"     -> S* (OCR output on GT regions)
        "total"   -> S  (OCR output on predicted regions)

    Attributes:
        d_pars_macro:  SpACER_macro(R, Q) — parsing error, page level.
        d_pars_micro:  SpACER_micro(R, Q) — parsing error, pooled over GT units.
        d_ocr_macro:   SpACER_macro(S*, Q) — OCR error, page level.
        d_ocr_micro:   SpACER_micro(S*, Q) — OCR error, pooled over GT units.
        d_int_macro:   SpACER_macro(S, R)  — interaction error, page level.
        d_int_micro:   SpACER_micro(S, R)  — interaction error, pooled over GT units.
        d_total_macro: SpACER_macro(S, Q)  — total error, page level.
        d_total_micro: SpACER_micro(S, Q)  — total error, pooled over GT units.
        units:         Per-unit counts behind the micro scores, as
                       ``units[component][gt_region_id]``. The key None holds
                       predictions assigned to no GT region. Empty for the
                       text-only ``spacer_decomp``.
    """

    d_pars_macro: Optional[float]
    d_pars_micro: Optional[float]
    d_ocr_macro: Optional[float]
    d_ocr_micro: Optional[float]
    d_int_macro: Optional[float]
    d_int_micro: Optional[float]
    d_total_macro: Optional[float]
    d_total_micro: Optional[float]
    units: Dict[str, Dict[Optional[int], SpACERUnit]] = field(default_factory=dict)


@dataclass(frozen=True)
class CPECounts:
    """Character Parsing Error event counts of one GT region, or of several pooled.

    The ``*_rate`` properties and ``cpe`` divide by ``n_chars``, and are None
    if it is 0. The overlap and overlap-trespass rates, and so CPE, can exceed
    1, as a character can be emitted any number of times.

    Attributes:
        missing:          Characters in no prediction.
        overlap:          Emissions in the character's own region beyond the first.
        trespass:         Characters emitted only in other regions.
        overlap_trespass: Emissions in other regions, beyond those in ``trespass``.
        correct:          Characters emitted in their own region at least once.
        received:         Foreign characters emitted by predictions assigned to
                          this region.
        n_chars:          GT characters.
    """

    missing: int
    overlap: int
    trespass: int
    overlap_trespass: int
    correct: int
    received: int
    n_chars: int

    def _rate(self, count: int) -> Optional[float]:
        return count / self.n_chars if self.n_chars else None

    @property
    def covered(self) -> int:
        """Characters in at least one prediction: correct + trespass.

        As MOTe coverage (1 - Missing). Not the ``covered`` state of
        ``compute_mote_masks``, which is covered exactly once and correctly.
        """
        return self.correct + self.trespass

    @property
    def errors(self) -> int:
        return self.missing + self.overlap + self.trespass + self.overlap_trespass

    @property
    def cpe(self) -> Optional[float]:
        """Character Parsing Error: erroneous events per GT character."""
        return self._rate(self.errors)

    @property
    def missing_rate(self) -> Optional[float]:
        return self._rate(self.missing)

    @property
    def overlap_rate(self) -> Optional[float]:
        return self._rate(self.overlap)

    @property
    def trespass_rate(self) -> Optional[float]:
        return self._rate(self.trespass)

    @property
    def overlap_trespass_rate(self) -> Optional[float]:
        return self._rate(self.overlap_trespass)

    @property
    def correct_rate(self) -> Optional[float]:
        return self._rate(self.correct)

    @property
    def covered_rate(self) -> Optional[float]:
        return self._rate(self.covered)

    @property
    def received_rate(self) -> Optional[float]:
        return self._rate(self.received)


@dataclass(frozen=True)
class CPEResult:
    """Character Parsing Error of one page.

    Attributes:
        page:    Counts pooled over the page.
        units:   Counts per GT region id. The key None, present only if needed,
                 holds what was received by predictions assigned to no region.
        own:     Per GT character, predictions of its own region containing it.
        foreign: Per GT character, other predictions containing it.
    """

    page: CPECounts
    units: Dict[Optional[int], CPECounts]
    own: np.ndarray
    foreign: np.ndarray

    @property
    def cpe(self) -> Optional[float]:
        """The page's CPE: erroneous emissions per ground-truth character."""
        return self.page.cpe

    def __str__(self) -> str:
        c = self.page
        if not c.n_chars:
            return "CPE  (no ground-truth characters)"
        return (f"CPE={c.cpe:.3f}  (Missing={c.missing_rate:.3f}  Overlap={c.overlap_rate:.3f}  "
                f"Trespass={c.trespass_rate:.3f}  Overlap+Trespass={c.overlap_trespass_rate:.3f})  "
                f"of {c.n_chars} characters")

    def as_dict(self) -> Dict[str, Optional[float]]:
        """Flat page scores: the rates (per ground-truth character), then the raw counts.

        Rates: ``cpe``, ``missing``, ``overlap``, ``trespass``,
        ``overlap_trespass``. Counts: ``n_<event>`` for each event, and
        ``n_chars``.
        """
        c = self.page
        out: Dict[str, Optional[float]] = {
            "cpe": c.cpe, "missing": c.missing_rate, "overlap": c.overlap_rate,
            "trespass": c.trespass_rate, "overlap_trespass": c.overlap_trespass_rate,
        }
        for name in ("missing", "overlap", "trespass", "overlap_trespass", "correct", "received"):
            out[f"n_{name}"] = getattr(c, name)
        out["n_chars"] = c.n_chars
        return out

    def ranked(self) -> List[Tuple[int, CPECounts]]:
        """GT regions as (id, counts), highest CPE first; regions without characters are left out."""
        scored = [(g, c) for g, c in self.units.items() if c.n_chars]
        return sorted(scored, key=lambda gc: (-gc[1].cpe, gc[0]))


@dataclass
class ClassMOTeResult:
    """Results of the class-level MOTe decomposition.

    ``classes`` defines the ordering of rows and columns in all matrices
    and the ordering of entries in all share vectors.

    Matrices are indexed [k, l] where k is the prediction class index and
    l is the ground-truth class index. Missing has no prediction class, so
    ``missing_share`` and ``missing_rate`` are indexed by GT class l.

    Attributes:
        classes: The class labels, in the order of the rows, columns and
            vector entries.
        coverage_matrix: K×K. Of the class-k prediction area on ground
            truth, the share that lands on class-l ground truth. Rows sum
            to 1; background is left out.
        overlap_matrix: K×K. Of the class-k predictions' area on ground
            truth that another prediction also covers, the share on class-l
            ground truth. Asymmetric.
        trespass_matrix: K×K. Of the class-k predictions' trespass, the
            share on class-l ground truth. The diagonal is trespass on other
            SSUs of the same class.
        coverage_share: Each predicted class's share of the page's coverage.
        overlap_share: Each predicted class's share of the page's Overlap.
        trespass_share: Each predicted class's share of the page's Trespass.
        missing_share: Each ground-truth class's share of the area no
            prediction covers.
        missing_rate: Each ground-truth class's own Missing: its uncovered
            area over its area.
        coverage_precision: Class k's predicted area on class-k ground
            truth, over its predicted area (background included).
        coverage_recall: Class k's predicted area on class-k ground truth,
            over the class's ground-truth area.
        coverage_f1: The harmonic mean of the two: the Dice score of the
            class's predicted and true areas.
        micro_precision: Coverage precision pooled over all classes.
        micro_recall: Coverage recall pooled over all classes.
        micro_f1: The harmonic mean of the two.
    """

    classes: List[Label]
    coverage_matrix: np.ndarray  # K×K  C[k,l]: share of class-k pred area on GT that lands on class-l GT
    overlap_matrix: np.ndarray  # K×K  O[k,l]: share of class-k overlapping GT area on class-l GT (asymmetric)
    trespass_matrix: np.ndarray  # K×K  T[k,l]: share of class-k trespass on class-l GT (diagonal = other same-class SSUs)
    coverage_share: np.ndarray  # K    fraction of total coverage attributable to class k
    overlap_share: np.ndarray  # K    fraction of total overlap attributable to class k
    trespass_share: np.ndarray  # K    fraction of total trespass attributable to class k
    missing_share: np.ndarray  # K    fraction of total missing GT area belonging to GT class l
    missing_rate: np.ndarray  # K    per-class Missing: uncovered class-l GT area / A^S_l
    coverage_precision: np.ndarray  # K  TP_k / A^P_k — background included, unlike coverage_matrix
    coverage_recall: np.ndarray  # K  TP_k / A^S_k — GT-area-normalised, not in coverage_matrix
    coverage_f1: np.ndarray  # K  harmonic mean of coverage_precision and coverage_recall
    micro_precision: float  # sum(TP_k) / sum(A^P_k) across all classes
    micro_recall: float  # sum(TP_k) / sum(A^S_k) across all classes
    micro_f1: float  # harmonic mean of micro_precision and micro_recall


@dataclass(frozen=True)
class ClassMOTeCounts:
    """Raw, unnormalised per-class pixel sums for one image (or an accumulation
    of several images via :func:`~mote_error.class_metrics.sum_class_counts`).

    Unlike :class:`ClassMOTeResult`, these are summable across images. The
    share vectors are *not* row-sums of the K×K numerators. Coverage and
    overlap shares split each pixel between classes pro rata (weight
    M^p_k / M^p), so that a pixel claimed by predictions of two classes is
    not counted twice; the K×K numerators count it once per class. The
    row-sums of ``trespass_numer`` equal ``trespass_share_numer`` whenever
    every GT SSU's class is in ``classes``; the share numerator is kept
    separately so SSUs outside the taxonomy still count towards the total.
    The three ``*_share_numer`` vectors and the three ``global_*`` scalars
    are tracked as independent accumulable quantities.

    Pass the accumulated totals to
    :func:`~mote_error.class_metrics.finalize_class_counts` to get the final
    matrices, shares, and precision/recall/F1.

    ``classes`` must be identical (same list, same order) across every
    instance that gets summed together — it is the fixed dataset-wide
    taxonomy, not derived per-image.
    """

    classes: List[Label]
    coverage_numer: np.ndarray  # K×K  sum(M^S_l & M^p,b_k)
    pred_area: np.ndarray  # K    A^P_k = sum(M^p,b_k)
    gt_area: np.ndarray  # K    A^S_k = sum(M^S_k)
    overlap_numer: np.ndarray  # K×K  sum(M^O & M^S_l * M^p_k), M^O = [M^p > 1]
    overlap_area: np.ndarray  # K    A^O_k = sum(M^O & M^S * M^p_k)
    trespass_numer: np.ndarray  # K×K  sum_{j in k} sum(M^S_{l\\i(j)} & M^p_j), owner excluded in every column
    coverage_share_numer: np.ndarray  # K  sum(M^S & M^p,b * M^p_k / M^p) — pro-rata coverage
    overlap_share_numer: np.ndarray  # K  sum(M^S * (M^p − M^p,b) * M^p_k / M^p) — pro-rata overlap
    trespass_share_numer: np.ndarray  # K  sum_{j in k} sum(M^S_{\\i(j)} & M^p_j)
    missing_numer: np.ndarray  # K  sum(M^S_l & ~M^p,b_global) — class-l GT area no prediction covers
    global_coverage_area: int  # sum(M^S & M^p,b_global) — union across all classes
    global_overlap_area: int  # sum(M^S & (M^p_global − M^p,b_global))
    global_trespass_pixels: int  # total trespass pixels across all classes
