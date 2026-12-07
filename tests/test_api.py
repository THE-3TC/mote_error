"""Tests for the top-level API: mote, cpe, cev and their inputs."""

import json
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

import mote_error
from mote_error import (
    CEVResult,
    GroundTruth,
    GroundTruthChars,
    MaskInstance,
    MOTeResult,
    Predictions,
    cev,
    cpe,
    load_limerick_example,
    mote,
    reconstruct_text,
)
from mote_error import core
from mote_error.inputs import boxes_to_xywh


# A 100x100 page with two GT regions, side by side.
SIZE = (100, 100)
GT_XYWH = np.array([[10, 10, 30, 30], [60, 10, 30, 30]], dtype=float)


def gt_two(ssu_ids=(1, 2), labels=None):
    return GroundTruth.from_boxes(GT_XYWH, "xywh", image_size=SIZE, ssu_ids=list(ssu_ids), labels=labels)


def chars_two():
    """'ab' in SSU 1 and 'cd' in SSU 2, centred in the two GT boxes."""
    return GroundTruthChars.from_positions(
        "abcd", xs=[20, 30, 70, 80], ys=[25, 25, 25, 25], ssu_ids=[1, 1, 2, 2], image_size=SIZE
    )


def poly(x, y, w, h):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


@pytest.fixture(scope="module")
def limerick():
    chars, image, pred_boxes = load_limerick_example()
    h, w = image.shape[:2]
    xywh = [[b["x"], b["y"], b["width"], b["height"]] for b in pred_boxes]
    return chars, image, pred_boxes, xywh, (w, h)


def test_top_level_is_small():
    assert set(mote_error.__all__) == {
        "mote", "cpe", "cev", "page_coverage", "PageCoverageResult", "GroundTruth", "GroundTruthChars", "Predictions",
        "MOTeResult", "CPEResult", "CEVResult", "MaskInstance",
        "read_alto", "words_to_chars", "read_alto_pages", "read_mets", "read_mets_pages", "read_doclang", "read_doclang_pages", "read_page_xml", "TextRegions", "tag_ssus", "write_page_xml", "write_alto", "write_doclang",
        "load_limerick_example", "load_spiritualist_example", "spiritualist_files", "reconstruct_text",
    }
    for name in core.__all__:
        assert hasattr(core, name)


# ---------------------------------------------------------------------------
# Box formats
# ---------------------------------------------------------------------------


class TestBoxFormats:
    def test_formats_agree(self):
        xywh = np.array([[10, 20, 30, 40]], dtype=float)
        assert np.allclose(boxes_to_xywh([[10, 20, 40, 60]], "xyxy"), xywh)
        assert np.allclose(boxes_to_xywh([[25, 40, 30, 40]], "cxcywh"), xywh)
        assert np.allclose(boxes_to_xywh(xywh, "xywh"), xywh)

    def test_normalized(self):
        out = boxes_to_xywh([[0.5, 0.5, 0.2, 0.4]], "cxcywh", normalized=True, image_size=(200, 100))
        assert np.allclose(out, [[80, 30, 40, 40]])

    def test_normalized_needs_size(self):
        with pytest.raises(ValueError, match="image_size"):
            boxes_to_xywh([[0.1, 0.1, 0.2, 0.2]], "xywh", normalized=True)

    def test_unknown_format(self):
        with pytest.raises(ValueError, match="fmt must be one of"):
            boxes_to_xywh([[0, 0, 1, 1]], "yolo")

    def test_wrong_format_is_caught(self):
        with pytest.raises(ValueError, match="check the fmt"):
            boxes_to_xywh([[50, 50, 10, 10]], "xyxy")

    def test_empty(self):
        assert boxes_to_xywh(np.zeros((0, 4)), "xyxy").shape == (0, 4)


# ---------------------------------------------------------------------------
# mote
# ---------------------------------------------------------------------------


class TestMote:
    def test_matches_core(self, limerick):
        chars, _, pred_boxes, xywh, (w, h) = limerick
        cw, ch = core.compute_canvas(w, h)
        expected = core.mote(
            core.boxes_to_gt_ssu_map(core.extract_ssu_boxes(chars), w, h, cw, ch),
            core.boxes_to_pred_masks(pred_boxes, w, h, cw, ch),
        )
        r = mote(GroundTruth.from_char_table(chars, image_size=(w, h)),
                 Predictions.from_boxes(xywh, "xywh"))
        assert isinstance(r, MOTeResult)
        assert r.route == "boxes" and r.canvas_size is None
        for k in ("mote", "missing", "overlap", "trespass", "excess"):
            assert getattr(r, k) == pytest.approx(getattr(expected, k), abs=1e-3)

    def test_mask_route_agrees(self, limerick):
        chars, _, _, xywh, size = limerick
        gt = GroundTruth.from_char_table(chars, image_size=size)
        boxes = mote(gt, Predictions.from_boxes(xywh, "xywh"))
        polys = mote(gt, Predictions.from_polygons([poly(*b) for b in xywh]))
        assert polys.route == "masks"
        assert polys.canvas_size == core.compute_canvas(*size)
        assert polys.mote == pytest.approx(boxes.mote, abs=0.01)
        # rectangles drawn as polygons cover exactly the rasterised boxes' pixels
        cw, ch = core.compute_canvas(*size)
        raster = core.mote(core.boxes_to_gt_ssu_map(core.extract_ssu_boxes(chars), *size, cw, ch),
                           core.boxes_to_pred_masks(load_limerick_example()[2], *size, cw, ch))
        assert polys.mote == pytest.approx(raster.mote, abs=1e-12)

    def test_predictions_in_another_frame(self, limerick):
        chars, _, _, xywh, (w, h) = limerick
        gt = GroundTruth.from_char_table(chars, image_size=(w, h))
        base = mote(gt, Predictions.from_boxes(xywh, "xywh"))
        doubled = Predictions.from_boxes(np.array(xywh) * 2, "xywh", image_size=(2 * w, 2 * h))
        assert mote(gt, doubled).mote == pytest.approx(base.mote)

    def test_per_class(self, limerick):
        chars, _, _, xywh, size = limerick
        gt = GroundTruth.from_char_table(chars, image_size=size)
        r = mote(gt, Predictions.from_boxes(xywh, "xywh", labels=["text"] * len(xywh)), per_class=True)
        assert set(r.per_class.classes) == {"headline", "text"}
        with pytest.raises(ValueError, match="labels on the predictions"):
            mote(gt, Predictions.from_boxes(xywh, "xywh"), per_class=True)

    def test_summary_and_plot(self, limerick):
        chars, image, _, xywh, size = limerick
        r = mote(GroundTruth.from_char_table(chars, image_size=size), Predictions.from_boxes(xywh, "xywh"))
        assert str(r).startswith("MOTe=")
        assert r.as_dict()["mote"] == r.mote
        assert r.plot(image) is not None
        assert r.canvas_size == core.compute_canvas(*size)

    def test_ssu_grouping_changes_trespass(self):
        span = Predictions.from_boxes([[10, 10, 80, 30]], "xywh")
        assert mote(gt_two((1, 2)), span).trespass > 0
        assert mote(gt_two((1, 1)), span).trespass == 0


# ---------------------------------------------------------------------------
# cpe
# ---------------------------------------------------------------------------


class TestCPE:
    def test_matches_core(self, limerick):
        chars, _, _, xywh, size = limerick
        expected = core.cpe(core.chars_to_region_chars(chars), np.array(xywh))
        r = cpe(GroundTruthChars.from_char_table(chars, image_size=size), Predictions.from_boxes(xywh, "xywh"))
        assert r.page.cpe == pytest.approx(expected.page.cpe)

    def test_route_independent(self, limerick):
        chars, _, _, xywh, size = limerick
        gtc = GroundTruthChars.from_char_table(chars, image_size=size)
        a = cpe(gtc, Predictions.from_boxes(xywh, "xywh"))
        b = cpe(gtc, Predictions.from_polygons([poly(*bx) for bx in xywh]))
        assert b.page.cpe == pytest.approx(a.page.cpe, abs=0.02)

    def test_perfect_and_trespassing(self):
        assert cpe(chars_two(), Predictions.from_boxes(GT_XYWH, "xywh")).page.cpe == 0
        span = cpe(chars_two(), Predictions.from_boxes([[10, 10, 80, 30]], "xywh"))
        assert span.page.trespass_rate > 0

    def test_rescales_predictions(self):
        doubled = Predictions.from_boxes(GT_XYWH * 2, "xywh", image_size=(200, 200))
        assert cpe(chars_two(), doubled).page.cpe == 0

    def test_needs_chars(self, limerick):
        with pytest.raises(TypeError, match="GroundTruthChars.from_char_table"):
            cpe(limerick[0], Predictions.from_boxes(GT_XYWH, "xywh"))


# ---------------------------------------------------------------------------
# cev
# ---------------------------------------------------------------------------


class TestCEVText:
    def test_perfect(self):
        r = cev("hello world", ["hello", "world"], ocr_on_gt="hello world")
        assert isinstance(r, CEVResult) and not r.spatial
        assert r.d_total == 0 and r.d_ocr == 0
        assert r.d_pars is None and r.d_int is None
        assert r.cdd.d_total == pytest.approx(0)

    def test_whitespace(self):
        assert cev("ab cd", "ab\ncd").d_total == 0
        assert cev("ab cd", "ab\ncd", ignore_whitespace=False).d_total > 0

    def test_without_ocr_on_gt(self):
        r = cev("abc", "abd")
        assert r.d_total > 0 and r.d_ocr is None and r.cdd.d_ocr is None

    def test_micro_d_ocr_needs_regions(self):
        page = cev("ab cd", "ab cd", ocr_on_gt="ab cd")
        assert page.spacer.d_ocr_micro is None
        # macro cancels a swap between regions; micro does not
        per = cev(["ab", "cd"], "abcd", ocr_on_gt=["ac", "bd"])
        assert per.d_ocr == 0
        assert per.spacer.d_ocr_micro > 0
        assert per.spacer.d_total_micro is None

    def test_length_checks(self):
        preds = Predictions.from_boxes(GT_XYWH, "xywh")
        with pytest.raises(ValueError, match="one string per predicted region"):
            cev("abcd", ["ab"], preds=preds)
        with pytest.raises(ValueError, match="one string per GT region"):
            cev(["ab", "cd"], "abcd", ocr_on_gt=["ab"])

    def test_word_mode(self):
        assert cev("the cat sat", "the cat sat", mode="word").d_total == 0
        assert cev("the cat sat", "the bat sat", mode="word").d_total > 0

    def test_bad_inputs(self, limerick):
        with pytest.raises(TypeError, match="GroundTruthChars.from_char_table"):
            cev(limerick[0], "text")
        with pytest.raises(ValueError, match="mode"):
            cev("a", "a", mode="line")


class TestCEVSpatial:
    def test_perfect(self):
        r = cev(chars_two(), ["ab", "cd"], ocr_on_gt={1: "ab", 2: "cd"},
                preds=Predictions.from_boxes(GT_XYWH, "xywh"))
        assert r.spatial
        for n in ("d_pars", "d_ocr", "d_int", "d_total"):
            assert getattr(r, n) == 0

    def test_parsing_error_isolated(self):
        # predictions miss 'b' and 'd'; OCR reads what is there perfectly
        preds = Predictions.from_boxes([[10, 10, 15, 30], [60, 10, 15, 30]], "xywh")
        r = cev(chars_two(), ["a", "c"], ocr_on_gt={1: "ab", 2: "cd"}, preds=preds)
        assert r.d_pars > 0 and r.d_ocr == 0 and r.d_int == 0
        assert r.d_total == pytest.approx(r.d_pars)

    def test_cdd_skips_absent_ocr_on_gt(self):
        r = cev(chars_two(), ["ab", "cd"], preds=Predictions.from_boxes(GT_XYWH, "xywh"))
        assert r.d_ocr is None and r.cdd.d_ocr is None

    def test_matches_text_route_on_d_total(self, limerick):
        chars, _, _, xywh, size = limerick
        gtc = GroundTruthChars.from_char_table(chars, image_size=size)
        preds = Predictions.from_boxes(xywh, "xywh")
        c = gtc.chars
        ocr = []
        for x, y, w, h in preds.boxes:
            m = (c.xs >= x) & (c.xs < x + w) & (c.ys >= y) & (c.ys < y + h)
            ocr.append("".join(c.tokens[m]))
        spatial = cev(gtc, ocr, preds=preds)
        text = cev(reconstruct_text(chars), ocr, preds=preds)
        assert spatial.d_total == pytest.approx(text.d_total)

    def test_requirements(self):
        preds = Predictions.from_boxes(GT_XYWH, "xywh")
        with pytest.raises(ValueError, match="needs preds"):
            cev(chars_two(), ["ab", "cd"])
        with pytest.raises(TypeError, match="one string per predicted"):
            cev(chars_two(), "abcd", preds=preds)
        with pytest.raises(TypeError, match="dict of SSU id"):
            cev(chars_two(), ["ab", "cd"], ocr_on_gt=["ab", "cd"], preds=preds)
        with pytest.raises(ValueError, match="not in gt"):
            cev(chars_two(), ["ab", "cd"], ocr_on_gt={9: "x"}, preds=preds)


def test_core_spacer_rejects_unpaired_lists():
    with pytest.raises(ValueError, match="pair up"):
        core.spacer_decomp({"gt": ["ab", "cd"], "total": "abcd"})


# ---------------------------------------------------------------------------
# Ground truth
# ---------------------------------------------------------------------------


class TestGroundTruth:
    def test_missing_ssu_ids_warns(self):
        with pytest.warns(UserWarning, match="its own SSU"):
            gt = GroundTruth.from_boxes(GT_XYWH, "xywh", image_size=SIZE)
        assert gt.ssu_ids.tolist() == [1, 2]

    def test_per_region_is_silent(self, recwarn):
        GroundTruth.from_boxes(GT_XYWH, "xywh", image_size=SIZE, ssu_ids="per_region")
        assert not [w for w in recwarn if issubclass(w.category, UserWarning)]

    def test_bad_ssu_ids(self):
        with pytest.raises(ValueError, match="positive"):
            gt_two((0, 1))
        with pytest.raises(ValueError, match="2 regions"):
            GroundTruth.from_boxes(GT_XYWH, "xywh", image_size=SIZE, ssu_ids=[1])
        with pytest.raises(ValueError, match="per_region"):
            GroundTruth.from_boxes(GT_XYWH, "xywh", image_size=SIZE, ssu_ids="each")
        with pytest.raises(TypeError, match="got 'ssu_1_col_1'.*factorize"):
            GroundTruth.from_boxes(GT_XYWH, "xywh", image_size=SIZE, ssu_ids=["ssu_1_col_1", "b"])

    def test_conflicting_labels_in_one_ssu(self):
        with pytest.raises(ValueError, match="different labels"):
            gt_two((1, 1), labels=["a", "b"])

    def test_from_ssu_map_matches_boxes(self):
        gt_map = np.zeros((100, 100), dtype=np.int32)
        gt_map[10:40, 10:40] = 1
        gt_map[10:40, 60:90] = 2
        preds = Predictions.from_boxes([[10, 10, 40, 30], [55, 10, 30, 30]], "xywh")
        a = mote(GroundTruth.from_ssu_map(gt_map), preds)
        b = mote(gt_two(), preds)
        assert a.route == "masks" and b.route == "boxes"
        assert a.mote == pytest.approx(b.mote, abs=1e-9)

    def test_from_ssu_map_rejects_floats(self):
        with pytest.raises(ValueError, match="integer"):
            GroundTruth.from_ssu_map(np.zeros((5, 5)))

    def test_from_polygons(self):
        gt = GroundTruth.from_polygons([poly(10, 10, 30, 30)], image_size=SIZE, ssu_ids=[1])
        r = mote(gt, Predictions.from_boxes([[10, 10, 30, 30]], "xywh"))
        assert r.route == "masks"
        assert r.missing == pytest.approx(0, abs=0.07)

    def test_chars(self, limerick):
        chars, _, _, _, size = limerick
        gtc = GroundTruthChars.from_char_table(chars, image_size=size)
        assert len(gtc) == len(chars)
        assert sorted(gtc.text) == sorted(chars["char"])
        with pytest.raises(ValueError, match="positive"):
            GroundTruthChars.from_positions("a", [1], [1], [0], image_size=SIZE)


# ---------------------------------------------------------------------------
# Predictions converters
# ---------------------------------------------------------------------------


class TestPredictions:
    def test_needs_one_representation(self):
        with pytest.raises(ValueError, match="exactly one"):
            Predictions()

    def test_score_threshold(self):
        p = Predictions.from_boxes(GT_XYWH, "xywh", scores=[0.9, 0.1], labels=["a", "b"],
                                   score_threshold=0.5)
        assert len(p) == 1 and p.labels == ["a"]
        with pytest.raises(ValueError, match="no scores"):
            Predictions.from_boxes(GT_XYWH, "xywh", score_threshold=0.5)

    def test_crops(self):
        image = np.arange(200 * 200).reshape(200, 200)  # double the predictions' frame
        p = Predictions.from_boxes(GT_XYWH, "xywh", image_size=SIZE)
        crops = p.crops(image)
        assert [c.shape for c in crops] == [(60, 60), (60, 60)]
        assert crops[0][0, 0] == image[20, 20]
        shapes = Predictions.from_polygons([poly(*b) for b in GT_XYWH], image_size=SIZE)
        assert np.allclose(shapes.bounding_boxes(), GT_XYWH)

    def test_from_masks_stack_and_instances(self):
        stack = np.zeros((2, 50, 50), dtype=bool)  # half resolution
        stack[0, 5:20, 5:20] = True
        stack[1, 5:20, 30:45] = True
        a = Predictions.from_masks(stack)
        b = Predictions.from_masks([MaskInstance(mask=m, label="x", score=0.8) for m in stack])
        assert a.image_size == (50, 50)
        assert b.labels == ["x", "x"] and b.scores.tolist() == [0.8, 0.8]
        assert np.allclose(a.bounding_boxes(), [[5, 5, 15, 15], [30, 5, 15, 15]])
        r = mote(gt_two(), a)
        assert r.route == "masks" and r.missing == pytest.approx(0, abs=1e-9)

    def test_from_masks_mismatched_sizes(self):
        with pytest.raises(ValueError, match="same shape"):
            Predictions.from_masks([np.zeros((5, 5)), np.zeros((6, 6))])

    def test_from_yolo_txt_detection(self, tmp_path):
        f = tmp_path / "page.txt"
        f.write_text("0 0.25 0.25 0.3 0.3 0.9\n1 0.75 0.25 0.3 0.3 0.2\n")
        p = Predictions.from_yolo_txt(f, image_size=SIZE, class_names=["text", "title"])
        assert p.is_boxes and np.allclose(p.boxes, GT_XYWH)
        assert p.labels == ["text", "title"]
        assert mote(gt_two(), p).mote == pytest.approx(0)
        kept = Predictions.from_yolo_txt(f, image_size=SIZE, score_threshold=0.5)
        assert len(kept) == 1 and kept.labels == [0]

    def test_from_yolo_txt_segmentation(self):
        p = Predictions.from_yolo_txt("0 0.1 0.1 0.4 0.1 0.4 0.4 0.1 0.4\n0 0.75 0.25 0.3 0.3\n",
                                      image_size=SIZE)
        assert not p.is_boxes and len(p) == 2
        assert mote(gt_two(), p).missing == pytest.approx(0, abs=0.01)

    def test_from_yolo_txt_mixed_confidence(self):
        with pytest.raises(ValueError, match="confidence"):
            Predictions.from_yolo_txt("0 .5 .5 .1 .1 .9\n0 .5 .5 .1 .1\n", image_size=SIZE)

    def test_from_coco_results(self, tmp_path):
        results = [
            {"image_id": 7, "category_id": 1, "bbox": [10, 10, 30, 30], "score": 0.9},
            {"image_id": 7, "category_id": 1, "bbox": [60, 10, 30, 30], "score": 0.3},
            {"image_id": 8, "category_id": 1, "bbox": [0, 0, 5, 5], "score": 0.9},
        ]
        path = tmp_path / "res.json"
        path.write_text(json.dumps(results))
        with pytest.raises(ValueError, match="image_id"):
            Predictions.from_coco(path)
        p = Predictions.from_coco(path, image_id=7)
        assert len(p) == 2 and p.labels == [1, 1]
        assert mote(gt_two(), p).mote == pytest.approx(0)
        assert len(Predictions.from_coco(results, image_id=7, score_threshold=0.5)) == 1

    def test_from_coco_segmentation_and_gt(self):
        from pycocotools import mask as mask_utils

        m = np.zeros((100, 100), dtype=np.uint8, order="F")
        m[10:40, 60:90] = 1
        rle = mask_utils.encode(m)
        rle["counts"] = rle["counts"].decode()
        coco = {
            "images": [{"id": 1, "width": 100, "height": 100}],
            "categories": [{"id": 3, "name": "text"}],
            "annotations": [
                {"image_id": 1, "category_id": 3, "bbox": [10, 10, 30, 30],
                 "segmentation": [[10, 10, 40, 10, 40, 40, 10, 40]], "attributes": {"ssu": 1}},
                {"image_id": 1, "category_id": 3, "bbox": [60, 10, 30, 30], "segmentation": rle,
                 "attributes": {"ssu": 1}},
            ],
        }
        p = Predictions.from_coco(coco, use_segmentation=True)
        assert p.labels == ["text", "text"] and p.image_size == (100, 100)
        r = mote(gt_two(), p)
        assert r.route == "masks" and r.missing == pytest.approx(0, abs=1e-9)
        gt = GroundTruth.from_coco(coco, ssu_key="ssu")
        assert gt.ssu_ids.tolist() == [1, 1] and gt.ssu_to_class == {1: "text"}

    def test_from_ultralytics_boxes(self):
        boxes = SimpleNamespace(
            xyxy=np.array([[20, 20, 80, 80], [120, 20, 180, 80]], dtype=float),
            conf=np.array([0.9, 0.8]),
            cls=np.array([0.0, 1.0]),
        )
        result = SimpleNamespace(orig_shape=(200, 200), boxes=boxes, masks=None,
                                 names={0: "text", 1: "title"})
        p = Predictions.from_ultralytics(result)
        assert p.labels == ["text", "title"] and p.image_size == (200, 200)
        assert mote(gt_two(), p).mote == pytest.approx(0)

    def test_from_ultralytics_masks(self):
        boxes = SimpleNamespace(xyxy=np.array([[10, 10, 40, 40.]]), conf=np.array([0.9]),
                                cls=np.array([0.0]))
        masks = SimpleNamespace(xy=[np.array(poly(10, 10, 30, 30), dtype=float)])
        result = SimpleNamespace(orig_shape=(100, 100), boxes=boxes, masks=masks, names={0: "text"})
        assert not Predictions.from_ultralytics(result).is_boxes
        assert Predictions.from_ultralytics(result, use_masks=False).is_boxes
        with pytest.raises(TypeError, match="single Results"):
            Predictions.from_ultralytics([result])

    def test_from_hf_detection(self):
        result = {"boxes": np.array([[10, 10, 40, 40], [60, 10, 90, 40.]]),
                  "scores": np.array([0.9, 0.4]), "labels": np.array([0, 1])}
        p = Predictions.from_hf_detection(result, id2label={0: "text", 1: "title"})
        assert p.labels == ["text", "title"]
        assert mote(gt_two(), p).mote == pytest.approx(0)


# ---------------------------------------------------------------------------
# Errors for unconverted inputs
# ---------------------------------------------------------------------------


class TestHints:
    @pytest.mark.parametrize(
        "obj, hint",
        [
            (np.zeros((3, 4)), "Predictions.from_boxes(boxes, fmt=..."),
            (np.zeros((3, 10, 10)), "Predictions.from_masks"),
            ({"boxes": 1, "scores": 1, "labels": 1}, "from_hf_detection"),
            ([{"image_id": 1, "bbox": [0, 0, 1, 1]}], "from_coco"),
            ("labels/page.txt", "from_yolo_txt"),
        ],
    )
    def test_prediction_hints(self, obj, hint):
        with pytest.raises(TypeError, match="Convert it first") as exc:
            mote(gt_two(), obj)
        assert hint in str(exc.value)

    @pytest.mark.parametrize(
        "obj, hint",
        [
            (np.zeros((3, 4)), "GroundTruth.from_boxes"),
            (np.zeros((50, 50), dtype=int), "GroundTruth.from_ssu_map"),
            ({"annotations": []}, "GroundTruth.from_coco"),
        ],
    )
    def test_ground_truth_hints(self, obj, hint):
        with pytest.raises(TypeError, match="Convert it first") as exc:
            mote(obj, Predictions.from_boxes(GT_XYWH, "xywh"))
        assert hint in str(exc.value)

    def test_char_table_and_chars_hints(self, limerick):
        with pytest.raises(TypeError, match="GroundTruth.from_char_table"):
            mote(limerick[0], Predictions.from_boxes(GT_XYWH, "xywh"))
        with pytest.raises(TypeError, match="GroundTruthChars is for cpe"):
            mote(chars_two(), Predictions.from_boxes(GT_XYWH, "xywh"))


def test_polygon_fill_matches_boxes():
    """A rectangle drawn as a polygon covers exactly the box route's pixels."""
    from mote_error.inputs import _fill_polygon, _paint_box

    for x, y, w, h in [(10.3, 10.7, 80.2, 40.4), (0, 0, 200, 100), (5.5, 2.5, 30, 7)]:
        box = np.zeros((100, 200), dtype=bool)
        _paint_box(box, np.array([x, y, w, h]), 1, 1, True)
        poly = _fill_polygon(np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]]), (200, 100))
        assert (box == poly).all()


# ---------------------------------------------------------------------------
# page_coverage: no ground truth
# ---------------------------------------------------------------------------


class TestPageCoverage:
    def test_shares_of_the_page(self):
        from mote_error import page_coverage
        # Two 40 x 50 boxes on a 100 x 100 page, sharing a 20 x 50 strip
        preds = Predictions.from_boxes([[0, 0, 40, 50], [20, 0, 40, 50]], "xywh", image_size=(100, 100))
        r = page_coverage(preds)
        assert r.coverage == pytest.approx(0.30) and r.overlap == pytest.approx(0.10)
        assert str(r) == "Coverage=0.300  Overlap=0.100"
        assert r.as_dict() == {"coverage": r.coverage, "overlap": r.overlap}

    def test_whole_page_and_empty(self):
        from mote_error import page_coverage
        full = page_coverage(Predictions.from_boxes([[0, 0, 100, 100]], "xywh"), image_size=(100, 100))
        assert full.coverage == pytest.approx(1.0) and full.overlap == 0
        none = page_coverage(Predictions.from_boxes(np.zeros((0, 4)), "xywh"), image_size=(100, 100))
        assert none.coverage == 0 and none.overlap == 0

    def test_needs_a_page_size(self):
        from mote_error import page_coverage
        with pytest.raises(ValueError, match="image_size"):
            page_coverage(Predictions.from_boxes([[0, 0, 10, 10]], "xywh"))
