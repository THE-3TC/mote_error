
from collections import Counter
from dataclasses import replace
from typing import Callable, Iterable, List, Dict, NamedTuple, Union, Tuple, Optional
import numpy as np

from mote_error.types import CDDDecomposition, RegionChars, SpACERDecomposition, SpACERUnit
from mote_error._distributions import PredRegions



# =============================================================================
# Token helpers
# =============================================================================


def text_to_counter(text: Union[str, List[str]], mode: str = "char") -> Counter:
    """Build a token-frequency Counter from text.

    Args:
        text: A single string or a list of strings (e.g. per-box OCR output).
              Lists are concatenated before counting.
        mode: ``'char'`` (default) counts individual characters;
              ``'word'`` splits on whitespace and counts word tokens.

    Returns:
        A Counter mapping token -> frequency.
    """
    if isinstance(text, list):
        joined = "".join(text) if mode == "char" else " ".join(text)
    else:
        joined = text

    if mode == "char":
        return Counter(joined)
    elif mode == "word":
        return Counter(joined.split())
    else:
        raise ValueError(f"mode must be 'char' or 'word', got {mode!r}")


# =============================================================================
# Distribution metrics
# =============================================================================


def shannon_entropy(p: np.ndarray) -> float:
    """Shannon entropy of a probability distribution.

    Args:
        p: 1D array of probabilities (must sum to 1).

    Returns:
        Entropy in bits.
    """
    p_nonzero = p[p > 0]
    return float(-np.sum(p_nonzero * np.log2(p_nonzero)))


def jensen_shannon_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon Divergence between two probability distributions.

    Args:
        p: 1D probability array.
        q: 1D probability array, same length as p.

    Returns:
        JSD value in [0, 1].
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)

    if not np.isclose(p.sum(), 1.0) and p.sum() > 0:
        p = p / p.sum()
    if not np.isclose(q.sum(), 1.0) and q.sum() > 0:
        q = q / q.sum()

    if p.sum() == 0 and q.sum() == 0:
        return 0.0
    elif p.sum() == 0:
        p = np.zeros_like(q)
    elif q.sum() == 0:
        q = np.zeros_like(p)

    m = 0.5 * (p + q)
    return float(shannon_entropy(m) - 0.5 * (shannon_entropy(p) + shannon_entropy(q)))


def jsd_distance(p: Counter, q: Counter) -> float:
    """sqrt-JSD between two token-frequency Counters.

    The default metric for :func:`cdd_decomp`. Any callable with the same
    signature ``(Counter, Counter) -> float`` can be substituted, e.g.
    total variation distance, earthmover distance, or angular distance.

    Args:
        p: First token frequency Counter.
        q: Second token frequency Counter.

    Returns:
        sqrt-JSD value in [0, 1].
    """
    all_tokens = sorted(set(p) | set(q))
    if not all_tokens:
        return 0.0

    p_arr = np.array([p.get(t, 0) for t in all_tokens], dtype=np.float64)
    q_arr = np.array([q.get(t, 0) for t in all_tokens], dtype=np.float64)

    p_total = p_arr.sum()
    q_total = q_arr.sum()

    p_dist = p_arr / p_total if p_total > 0 else np.zeros_like(p_arr)
    q_dist = q_arr / q_total if q_total > 0 else np.zeros_like(q_arr)

    return float(np.sqrt(jensen_shannon_divergence(p_dist, q_dist)))


# =============================================================================
# SpACER / SpAWER
#
# Count-based metric, analogous to CER. Kept deliberately separate from the
# distribution-based CDD metrics: SpACER operates on raw token counts, not
# normalised probability distributions.
#
#   SpACER = (E_hat + D + I) / (2 * C)
#
# E_hat is the L1 distance between the reference and predicted count vectors,
# D the net deletion count and I the net insertion count. Mirroring CER's
# (S + D + I) / N, a pure deletion of k tokens, a pure insertion of k tokens
# and k substitutions all score k / C.
#
# Micro SpACER applies the same formula to each GT unit (an SSU, or any GT
# region) and sums numerators and denominators before dividing:
#
#   SpACER_micro = sum_j (E_hat_j + D_j + I_j) / (2 * sum_j C_j)
#
# so errors in one unit cannot cancel against another. Summing over the units
# of a page or of a whole dataset gives the page or dataset score; see
# SpACERUnit and pool_spacer. Macro is the case where the page is one unit.
#
# =============================================================================


class SpACERCounts(NamedTuple):
    """Raw SpACER components returned by :func:`_spacer_counts`.

    Attributes:
        E_hat:   L1 norm of element-wise count differences (aggregated).
        C:       Total token count in the reference.
        D_macro: max(0, total_ref - total_pred), page-level deletion count.
        I_macro: max(0, total_pred - total_ref), page-level insertion count.
        D_micro: Sum over boxes of max(0, ref_j - pred_j), box-level deletions.
        I_micro: Sum over boxes of max(0, pred_j - ref_j), box-level insertions.
        E_hat_micro: Sum over boxes of the box-level L1 norms.
    """

    E_hat: float
    C: float
    D_macro: float
    I_macro: float
    D_micro: float
    I_micro: float
    E_hat_micro: float


def _l1(a: Counter, b: Counter) -> int:
    """L1 distance between two count vectors."""
    return sum(abs(a.get(t, 0) - b.get(t, 0)) for t in set(a) | set(b))


def _spacer_counts(
    ref_boxes: List[Counter],
    pred_boxes: List[Counter],
) -> SpACERCounts:
    """Compute raw SpACER components from per-box token-frequency Counters.

    Args:
        ref_boxes:  Per-box reference Counters (ground truth).
        pred_boxes: Per-box prediction Counters (OCR output).
                    Must have the same length as ref_boxes.

    Returns:
        :class:`SpACERCounts`. At page level exactly one of D_macro / I_macro
        is non-zero and ``D_macro + I_macro == |total_ref - total_pred|``;
        at box level ``D_micro + I_micro == sum_j |ref_j - pred_j|``.
    """
    if len(ref_boxes) != len(pred_boxes):
        raise ValueError(
            f"per-box lists must pair up: got {len(ref_boxes)} reference boxes and "
            f"{len(pred_boxes)} prediction boxes. Pass page-level strings when the "
            "boxes do not correspond one to one."
        )
    agg_ref: Counter = Counter()
    agg_pred: Counter = Counter()
    D_micro = 0.0
    I_micro = 0.0
    E_hat_micro = 0.0

    for ref_c, pred_c in zip(ref_boxes, pred_boxes):
        agg_ref += ref_c
        agg_pred += pred_c
        ref_total = sum(ref_c.values())
        pred_total = sum(pred_c.values())
        D_micro += max(0, ref_total - pred_total)
        I_micro += max(0, pred_total - ref_total)
        E_hat_micro += _l1(ref_c, pred_c)

    E_hat = _l1(agg_ref, agg_pred)

    C = float(sum(agg_ref.values()))
    total_ref = sum(agg_ref.values())
    total_pred = sum(agg_pred.values())
    D_macro = float(max(0, total_ref - total_pred))
    I_macro = float(max(0, total_pred - total_ref))

    return SpACERCounts(
        float(E_hat), C, D_macro, I_macro, float(D_micro), float(I_micro), float(E_hat_micro)
    )


def _spacer_score(E_hat: float, D: float, I: float, C: float) -> float:
    """Apply the SpACER formula: (E_hat + D + I) / (2 * C)."""
    if C == 0:
        return 0.0
    return (E_hat + D + I) / (2.0 * C)


def spacer(reference: Counter, prediction: Counter) -> float:
    """Macro SpACER between two token-frequency Counters.

    Treats both Counters as single-box inputs so D is computed at page level.
    Equivalent to ``spacer_micro([reference], [prediction])``.

    Args:
        reference:  GT token-frequency Counter.
        prediction: Predicted token-frequency Counter.

    Returns:
        Macro SpACER score. 0.0 when both are empty. Can exceed 1.0.
    """
    k = _spacer_counts([reference], [prediction])
    return _spacer_score(k.E_hat, k.D_macro, k.I_macro, k.C)


def spacer_micro(
    ref_boxes: List[Counter],
    pred_boxes: List[Counter],
) -> float:
    """Micro SpACER from paired token-frequency Counters, one pair per GT unit.

    E_hat, D and I are all computed per unit and summed before dividing by the
    total reference count, so neither a token nor a length error in one unit
    can cancel against another (as it would in the page-level macro count).
    This is the mean of the per-unit scores weighted by unit length.

    Args:
        ref_boxes:  Per-unit GT Counters.
        pred_boxes: Per-unit prediction Counters (same length as ref_boxes).

    Returns:
        Micro SpACER score. 0.0 when all boxes are empty. Can exceed 1.0.
    """
    k = _spacer_counts(ref_boxes, pred_boxes)
    return _spacer_score(k.E_hat_micro, k.D_micro, k.I_micro, k.C)


def pool_spacer(units: Iterable[SpACERUnit]) -> float:
    """Micro SpACER of any collection of units: one page, or a whole dataset.

    Args:
        units: :class:`~mote_error.types.SpACERUnit` counts, for example
            ``d.units["d_total"].values()`` of one page's decomposition, or of
            many pages chained together.

    Returns:
        ``sum(numerators) / (2 * sum(C))``. 0.0 when the pooled C is 0.
    """
    units = list(units)
    return _spacer_score(
        sum(u.E_hat for u in units),
        sum(u.D for u in units),
        sum(u.I for u in units),
        sum(u.C for u in units),
    )


def _spacer_units(
    ref: Dict[Optional[int], Counter],
    pred: Dict[Optional[int], Counter],
    gt: Dict[Optional[int], Counter],
) -> Dict[Optional[int], SpACERUnit]:
    """Per-unit counts of pred against ref, with C taken from the ground truth."""
    out = {}
    for j in sorted(set(ref) | set(pred) | set(gt), key=lambda k: (k is None, k)):
        ref_c, pred_c = ref.get(j, Counter()), pred.get(j, Counter())
        net = sum(pred_c.values()) - sum(ref_c.values())
        out[j] = SpACERUnit(
            E_hat=_l1(ref_c, pred_c),
            D=max(0, -net),
            I=max(0, net),
            C=sum(gt.get(j, Counter()).values()),
        )
    return out


# =============================================================================
# Decomposition API
#
# Both cdd_decomp and spacer_decomp accept the same named-dict interface:
#
#   {
#     "gt":      str | List[str] | Counter,   ->  Q  (full ground truth)
#     "parsing": str | List[str] | Counter,   ->  R  (GT tokens in predicted regions)
#     "ocr":     str | List[str] | Counter,   ->  S* (OCR on GT regions)
#     "total":   str | List[str] | Counter,   ->  S  (OCR on predicted regions)
#   }
#
# Counter values are used directly (no text_to_counter call), allowing
# distributions built from spatial data (e.g. build_R) to be passed in.
#
# Missing keys yield None for the components that require them:
#
#   d_pars  requires "gt" and "parsing"
#   d_ocr   requires "gt" and "ocr"
#   d_int   requires "parsing" and "total"
#   d_total requires "gt" and "total"
#
# =============================================================================


def _normalise_box_texts(value: Union[str, List[str]]) -> List[str]:
    """Wrap a plain string in a list; leave a list unchanged."""
    return [value] if isinstance(value, str) else value


def cdd_decomp(
    named_dict: Dict[str, Union[str, List[str], Counter]],
    metric: Callable[[Counter, Counter], float] = jsd_distance,
    mode: str = "char",
) -> CDDDecomposition:
    """Compute the four-way CDD decomposition from a named text dictionary.

    Args:
        named_dict: Dict with any subset of keys ``"gt"``, ``"parsing"``,
                    ``"ocr"``, ``"total"``. Values may be:

                    - A plain string or list of strings — converted via
                      :func:`text_to_counter` using ``mode``.
                    - A pre-built ``Counter`` — used directly. This is
                      necessary when a distribution was built from spatial
                      data (e.g. ``build_R`` from :mod:`mote_error._distributions`)
                      and cannot be reconstructed from text alone.

        metric:     Callable ``(Counter, Counter) -> float`` used to compare
                    each pair of distributions. Defaults to :func:`jsd_distance`
                    (sqrt-JSD). Any symmetric distribution distance can be
                    substituted (TVD, earthmover, angular distance, etc.).
        mode:       ``'char'`` (default) or ``'word'``. Passed to
                    :func:`text_to_counter` when building Counters from text.
                    Ignored for values that are already Counters.

    Returns:
        :class:`CDDDecomposition` with None for any component whose required
        keys were absent.
    """
    counters: Dict[str, Counter] = {
        k: v if isinstance(v, Counter) else text_to_counter(v, mode)
        for k, v in named_dict.items()
    }

    def _cmp(a: str, b: str) -> Optional[float]:
        if a in counters and b in counters:
            return metric(counters[a], counters[b])
        return None

    return CDDDecomposition(
        d_pars=_cmp("parsing", "gt"),
        d_ocr=_cmp("ocr", "gt"),
        d_int=_cmp("total", "parsing"),
        d_total=_cmp("total", "gt"),
    )


def spacer_decomp(
    named_dict: Dict[str, Union[str, List[str]]],
    mode: str = "char",
) -> SpACERDecomposition:
    """Compute the four-way SpACER decomposition from a named text dictionary.

    Both macro and micro variants are returned for each component since they
    share the same intermediate computation.

    Args:
        named_dict: Dict with any subset of keys ``"gt"``, ``"parsing"``,
                    ``"ocr"``, ``"total"``. Values are plain strings or
                    per-box lists of strings. Per-box lists are required for
                    a meaningful micro score; plain strings produce identical
                    macro and micro values.
        mode:       ``'char'`` (default) or ``'word'``. Passed to
                    :func:`text_to_counter` when building per-box Counters.

    Returns:
        :class:`SpACERDecomposition` with None for any component whose
        required keys were absent.
    """
    box_counters: Dict[str, List[Counter]] = {
        k: [text_to_counter(box, mode) for box in _normalise_box_texts(v)]
        for k, v in named_dict.items()
    }

    def _cmp(ref_key: str, pred_key: str) -> Tuple[Optional[float], Optional[float]]:
        if ref_key not in box_counters or pred_key not in box_counters:
            return None, None
        k = _spacer_counts(box_counters[ref_key], box_counters[pred_key])
        return (
            _spacer_score(k.E_hat, k.D_macro, k.I_macro, k.C),
            _spacer_score(k.E_hat_micro, k.D_micro, k.I_micro, k.C),
        )

    pars_mac, pars_mic = _cmp("gt", "parsing")
    ocr_mac, ocr_mic = _cmp("gt", "ocr")
    int_mac, int_mic = _cmp("parsing", "total")
    tot_mac, tot_mic = _cmp("gt", "total")

    return SpACERDecomposition(
        d_pars_macro=pars_mac,
        d_pars_micro=pars_mic,
        d_ocr_macro=ocr_mac,
        d_ocr_micro=ocr_mic,
        d_int_macro=int_mac,
        d_int_micro=int_mic,
        d_total_macro=tot_mac,
        d_total_micro=tot_mic,
    )


# =============================================================================
# Spatial decomposition API
#
# Full-information CDD / SpACER decomposition from four structured inputs:
#
#   gt_chars          RegionChars  ->  Q  (all GT tokens) and per-GT-region
#                                      GT token counts (S* micro reference)
#   pred_region_pixels RegionPixels -> R  (GT tokens captured by predicted
#                                      regions, via pixel-coordinate join)
#   pred_gt_ocr       Dict[int,str] -> S* (OCR on GT regions, keyed by
#                                      gt_region_id)
#   pred_parse_ocr    Dict[int,str] -> S  (OCR on predicted regions, keyed
#                                      by pred_region_id)
#
# The micro scores are all computed per GT region. Each predicted region is
# assigned to one GT region (by default the one holding most of the GT tokens
# it contains), and everything it contains or reads counts towards that region.
# Predicted regions holding no GT token are unassigned and count as insertions.
# All four micro components are divided by the same GT token count, so
# d_total_micro <= d_pars_micro + d_int_micro.
#
# =============================================================================


def cdd_decomp_spatial(
    gt_chars: RegionChars,
    pred_region_pixels: PredRegions,
    pred_gt_ocr: Dict[int, str],
    pred_parse_ocr: Dict[int, str],
    metric: Callable[[Counter, Counter], float] = jsd_distance,
    mode: str = "char",
) -> CDDDecomposition:
    """CDD decomposition from four structured spatial inputs.

    Builds the Q, R, S*, and S distributions internally and delegates to
    :func:`cdd_decomp`.

    Args:
        gt_chars:           GT characters with pixel midpoints and GT region
                            ids. Provides Q and the per-GT-region reference
                            counts used to isolate OCR error.
        pred_region_pixels: Pixel membership for predicted regions. Used to
                            build R via a pixel-coordinate join with
                            ``gt_chars``.
        pred_gt_ocr:        OCR output on GT regions, keyed by GT region id.
                            Builds S* (OCR error in isolation).
        pred_parse_ocr:     OCR output on predicted regions, keyed by
                            predicted region id. Builds S (combined error).
        metric:             Callable ``(Counter, Counter) -> float``.
                            Defaults to :func:`jsd_distance` (sqrt-JSD).
        mode:               ``'char'`` (default) or ``'word'``. Passed to
                            :func:`text_to_counter` when tokenising OCR text.

    Returns:
        :class:`CDDDecomposition`. Components requiring absent data are None.
    """
    from mote_error._distributions import build_R_spatial

    Q = Counter(gt_chars.tokens.tolist())
    R_agg, _ = build_R_spatial(gt_chars, pred_region_pixels)
    S_star = text_to_counter(list(pred_gt_ocr.values()), mode) if pred_gt_ocr else Counter()
    S = text_to_counter(list(pred_parse_ocr.values()), mode) if pred_parse_ocr else Counter()

    bags = {"gt": Q, "parsing": R_agg}
    if pred_gt_ocr:
        bags["ocr"] = S_star
    if pred_parse_ocr:
        bags["total"] = S
    return cdd_decomp(bags, metric=metric, mode=mode)


def assign_to_gt(gt_chars: RegionChars, pred_regions: PredRegions) -> Dict[int, int]:
    """Assign each predicted region to the GT region holding most of its GT tokens.

    Ties go to the lowest GT region id. Predicted regions containing no GT
    token are left out. This is MOTe's ownership rule with area replaced by
    token count, as the OCR decompositions have no GT geometry.

    Args:
        gt_chars:     GT characters with pixel midpoints and GT region ids.
        pred_regions: Predicted regions, as in :func:`spacer_decomp_spatial`.

    Returns:
        Dict mapping predicted region id to GT region id.
    """
    from mote_error._distributions import build_R_spatial

    ids = replace(gt_chars, tokens=gt_chars.region_ids.astype(object))
    _, per_pred = build_R_spatial(ids, pred_regions)
    return {
        j: int(min(counts, key=lambda g: (-counts[g], g))) for j, counts in per_pred.items()
    }


def spacer_decomp_spatial(
    gt_chars: RegionChars,
    pred_region_pixels: PredRegions,
    pred_gt_ocr: Dict[int, str],
    pred_parse_ocr: Dict[int, str],
    mode: str = "char",
    pred_to_gt: Optional[Dict[int, int]] = None,
) -> SpACERDecomposition:
    """SpACER decomposition from four structured spatial inputs.

    Macro scores treat the page as one unit. Micro scores are computed per GT
    region and pooled over the page: a predicted region's tokens count towards
    the GT region it is assigned to. A GT region should therefore be a unit
    whose text belongs together, such as an SSU. With GT finer than that (for
    example lines), a predicted region spanning several is penalised as
    misassigned even if its text is perfect.

    Args:
        gt_chars:           GT characters with pixel midpoints and GT region
                            ids.
        pred_region_pixels: Pixel membership for predicted regions, or an
                            (M, 4) array of [x, y, w, h] boxes.
        pred_gt_ocr:        OCR output on GT regions keyed by GT region id.
        pred_parse_ocr:     OCR output on predicted regions keyed by
                            predicted region id.
        mode:               ``'char'`` (default) or ``'word'``.
        pred_to_gt:         GT region id of each predicted region id. Regions
                            left out are unassigned. Defaults to
                            :func:`assign_to_gt`.

    Returns:
        :class:`SpACERDecomposition`, with the per-GT-region counts in
        ``units``. Components requiring absent data are ``None``.
    """
    from mote_error._distributions import build_R_spatial

    Q = Counter(gt_chars.tokens.tolist())
    R_agg, R_per_pred = build_R_spatial(gt_chars, pred_region_pixels)
    if pred_to_gt is None:
        pred_to_gt = assign_to_gt(gt_chars, pred_region_pixels)

    def _by_gt(per_pred: Dict[int, Counter]) -> Dict[Optional[int], Counter]:
        """Sum the predicted regions assigned to each GT region (None = unassigned)."""
        out: Dict[Optional[int], Counter] = {}
        for j, counts in per_pred.items():
            out.setdefault(pred_to_gt.get(j), Counter()).update(counts)
        return out

    def _macro(ref: Counter, pred: Counter) -> float:
        k = _spacer_counts([ref], [pred])
        return _spacer_score(k.E_hat, k.D_macro, k.I_macro, k.C)

    Q_j: Dict[Optional[int], Counter] = {}
    for tok, rid in zip(gt_chars.tokens.tolist(), gt_chars.region_ids.tolist()):
        Q_j.setdefault(rid, Counter())[tok] += 1
    R_j = _by_gt(R_per_pred)

    macro: Dict[str, float] = {}
    units: Dict[str, Dict[Optional[int], SpACERUnit]] = {}

    if Q or R_agg:
        macro["d_pars"] = _macro(Q, R_agg)
        units["d_pars"] = _spacer_units(Q_j, R_j, Q_j)

    if pred_gt_ocr:
        S_star_j = {rid: text_to_counter(text, mode) for rid, text in pred_gt_ocr.items()}
        macro["d_ocr"] = _macro(Q, sum(S_star_j.values(), Counter()))
        units["d_ocr"] = _spacer_units(Q_j, S_star_j, Q_j)

    if pred_parse_ocr:
        S_per_pred = {j: text_to_counter(text, mode) for j, text in pred_parse_ocr.items()}
        S_agg = sum(S_per_pred.values(), Counter())
        S_j = _by_gt(S_per_pred)
        macro["d_int"] = _macro(R_agg, S_agg)
        units["d_int"] = _spacer_units(R_j, S_j, Q_j)
        macro["d_total"] = _macro(Q, S_agg)
        units["d_total"] = _spacer_units(Q_j, S_j, Q_j)

    micro = {name: pool_spacer(u.values()) for name, u in units.items()}
    return SpACERDecomposition(
        **{f"{n}_macro": macro.get(n) for n in ("d_pars", "d_ocr", "d_int", "d_total")},
        **{f"{n}_micro": micro.get(n) for n in ("d_pars", "d_ocr", "d_int", "d_total")},
        units=units,
    )
