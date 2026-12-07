import marimo

__generated_with = "0.20.4"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    # MOTe on NCSE: a worked example

    This is the first of two notebooks. Here we evaluate **document layout parsing** with the
    **MOTe** error. The second notebook (`Tutorial_2_the_CEV.py`) picks up the predictions saved
    here and evaluates the **OCR** stage with the CEV.

    MOTe decomposes layout error into four quantities, each defined over the pixels of a
    **Structural Semantic Unit** (SSU) — a semantically complete region such as a whole article,
    which may be split across several columns:

    - **Missing (M)** — the fraction of ground-truth SSU pixels that no prediction covers, the
      complement of Coverage. Lower is better.
    - **Overlap (O)** — redundant prediction: SSU pixels claimed by more than one predicted
      region, counted once per extra claim. Lower is better.
    - **Trespass (T)** — predictions that straddle a boundary, pulling pixels from an SSU other
      than the one they mostly belong to. This is what punishes merging two articles into one
      region. Lower is better.
    - **excess (E)** — predicted pixels that fall on background. Reported alongside, but *not*
      part of the composite error.

    $$\text{MOTe} = M + O + T$$

    A perfect parse scores 0 and a page with no predictions scores 1. Values above 1 are
    possible, when Overlap and Trespass outweigh the area the predictions cover.

    Every pixel is assigned exactly one state, so the components cannot double-count.

    ## Why not IoU or F1?

    IoU and F1 match *one predicted box to one ground-truth box*. That assumes the prediction and
    the ground truth agree on what a "thing" is. In newspapers they do not: a layout model emits
    columns and blocks, while the semantically meaningful unit is the article. In the NCSE test
    set the ground truth averages about **12 boxes but only about 5 SSUs per page** — so a model
    can find every column perfectly and still score badly under F1 simply for disagreeing about
    granularity.

    MOTe scores the pixel coverage of the SSUs, making it robust to granularity differences.

    By the end of this notebook you will have, for **two** layout models, a per-page score table,
    a dataset-level summary, and a folder of colour-coded diagnostic images showing exactly where
    each model's pixels went.
    """
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## Configuration

    Everything the notebook needs is a folder of page images and a ground-truth CSV. Both are
    plain strings — point them at your own data to reuse this notebook. Note your GT may be in
    a different format to the NCSE example and may need converting to a MOTe-compatible format.

    The ground-truth CSV needs the columns `filename, x1, y1, x2, y2, class, ssu_id, ssu_class`.
    If it also carries `image_width`, coordinates are rescaled automatically when the CSV was
    recorded at a different resolution than the images on disk.

    Try the example using the default "**ncse_testset_bboxes.csv**" file which has SSU's, then
    try again using the "**ncse_testset_bboxes_nossu.csv**" where each region is it's own 
    bounding box. It is worth considering if there are differences why they are there, whether
    this is always the case, and what the implications are for your own data.
    """
    )
    return


@app.cell
def _():
    # --- Point these at your data -------------------------------------------------
    NCSE_IMAGES_DIR = "mote_error/data/ncsev2/images"
    NCSE_GT_CSV = "mote_error/data/ncsev2/ncse_testset_bboxes.csv"

    # --- Where results are written ------------------------------------------------
    PRED_DIR = "outputs/predictions"
    FIG_DIR = "outputs/figures"

    # --- Compute ------------------------------------------------------------------
    DEVICE = "cuda"  # "cuda", "mps" or "cpu"
    BATCH_SIZE = 8
    N_FIGURES = 5  # pages to render per model; None renders all
    return (
        BATCH_SIZE,
        DEVICE,
        FIG_DIR,
        NCSE_GT_CSV,
        NCSE_IMAGES_DIR,
        N_FIGURES,
        PRED_DIR,
    )


@app.cell
def _():
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from PIL import Image

    from mote_error import GroundTruth, Predictions, mote
    from mote_error.core import f1, mean_iou  # the instance-matching baselines
    from mote_error.dataset import NCSEDataset

    return (
        GroundTruth,
        Image,
        NCSEDataset,
        Path,
        Predictions,
        f1,
        mean_iou,
        mote,
        np,
        pd,
        plt,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## 1. Load the dataset

    `NCSEDataset` joins its paths with `pathlib`, so passing an **absolute** path as
    `csv_filename` or `images_subdir` overrides the root argument entirely. That is what lets the
    images folder and the ground-truth CSV live in unrelated places.

    Each sample is a dict: `{"image_path", "annotations", "filename"}`, where every annotation is
    `{"x", "y", "width", "height", "class", "ssu_id", "ssu_class", "confidence", "page_id"}` in
    **XYWH pixel** coordinates.
    """
    )
    return


@app.cell
def _(NCSE_GT_CSV, NCSE_IMAGES_DIR, NCSEDataset, pd):
    dataset = NCSEDataset(
        ".",
        split="test",
        csv_filename=NCSE_GT_CSV,
        images_subdir=NCSE_IMAGES_DIR,
    )
    dataset.load()

    # Coverage check. The loader silently skips any CSV filename with no matching image
    # file, so a mismatch would otherwise show up only as a quietly short results table.
    _csv_pages = pd.read_csv(NCSE_GT_CSV)["filename"].nunique()
    print(f"Pages resolved: {len(dataset)} / {_csv_pages} in the ground-truth CSV")
    if len(dataset) < _csv_pages:
        print(
            "  WARNING: some pages did not resolve. Image filenames must match the CSV\n"
            "  'filename' column exactly (including extension)."
        )
    return (dataset,)


@app.cell
def _(dataset, pd):
    # How much does prediction granularity differ from semantic granularity?
    _rows = [
        {
            "filename": dataset[_i]["filename"],
            "gt_boxes": len(dataset[_i]["annotations"]),
            "ssus": len({_a["ssu_id"] for _a in dataset[_i]["annotations"]}),
        }
        for _i in range(len(dataset))
    ]
    granularity_df = pd.DataFrame(_rows)
    print(
        f"Mean GT boxes per page: {granularity_df.gt_boxes.mean():.1f}\n"
        f"Mean SSUs per page:     {granularity_df.ssus.mean():.1f}"
    )
    granularity_df.head(10)
    return (granularity_df,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ### What an SSU looks like

    Below, one page's ground-truth boxes are coloured **by `ssu_id`**. Boxes sharing a colour
    belong to the same semantic unit, typically one article running across several columns.
    This distinguishes the MOTe from the traditional IoU/F1 approaches which are purely spatial,
    and do not include semantic information.
    """
    )
    return


@app.cell
def _(Image, dataset, plt):
    _sample = dataset[0]
    _img = Image.open(_sample["image_path"]).convert("RGB")

    _fig, _ax = plt.subplots(figsize=(7, 10))
    _ax.imshow(_img)
    _ssu_ids = sorted({_a["ssu_id"] for _a in _sample["annotations"]})
    _cmap = plt.get_cmap("tab10")
    for _ann in _sample["annotations"]:
        _c = _cmap(_ssu_ids.index(_ann["ssu_id"]) % 10)
        _ax.add_patch(
            plt.Rectangle(
                (_ann["x"], _ann["y"]),
                _ann["width"],
                _ann["height"],
                fill=False,
                edgecolor=_c,
                linewidth=2.5,
            )
        )
        _ax.text(
            _ann["x"] + 4,
            _ann["y"] + 22,
            f"SSU {_ann['ssu_id']}",
            color="white",
            fontsize=9,
            bbox={"facecolor": _c, "edgecolor": "none", "pad": 1.5},
        )
    _ax.set_title(
        f"{_sample['filename']}\n"
        f"{len(_sample['annotations'])} GT boxes, {len(_ssu_ids)} SSUs"
    )
    _ax.axis("off")
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ### Using your own data

    MOTe needs two things: **ground-truth regions, each carrying an SSU id**, and the
    **image size**. The size is required because *excess* divides by the background area.

    Both go into a `GroundTruth`, and the model's output into a `Predictions`:

    ```python
    gt = GroundTruth.from_boxes(gt_xywh, "xywh", image_size=(w, h), ssu_ids=ssu_ids)
    preds = Predictions.from_boxes(pred_xywh, "xywh")
    result = mote(gt, preds)
    ```

    When both sides are boxes, as here, MOTe is computed exactly, with nothing rasterised.
    Polygons and masks (`from_polygons`, `from_masks`) work the same way and are drawn onto a
    canvas. There are converters for Ultralytics, COCO and HuggingFace output, and readers for
    PAGE, ALTO, METS and DocLang files, which can also infer the SSUs (`tag_ssus`): see the
    [recipes](https://mote.the3tc.ai/examples/recipes/).

    All the loaders in `mote_error.dataset` return the same annotation structure:

    ```python
    {"x", "y", "width", "height", "class", "ssu_id", "ssu_class", "confidence", "page_id"}
    ```

    with each sample being `{"image_path", "annotations", "filename"}`. Adding a new dataset
    requires just creating a loader that emits those dicts. The `ssu_id` is the only 
    genuinely dataset-specific work although this can be automated if your data has a 
    hierarchical structure, or each region can be its own SSU (`ssu_ids="per_region"`).

    Two things to get right:

    1. **SSU ids are positive integers.** Labels such as `"article_3"` raise an error that
       says how to map them (`pd.factorize(labels)[0] + 1`).
    2. **Ground-truth boxes must be in the frame of the `image_size` you pass.** NCSE needs
       rescaling because its CSV was recorded at a different resolution than the PNGs; the
       loader does this automatically when the CSV carries `image_width`. Predictions made
       on a different-sized image can say so with `Predictions.from_boxes(..., image_size=)`,
       and are rescaled to the ground truth.

    Where ground-truth boxes overlap, the first box in the array wins the shared pixels, so
    their order matters.

    """
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## 2. Load the layout models

    Both models implement the same `LayoutModel` contract, so everything downstream is identical:

    ```python
    model.predict_batch(paths) -> List[List[{"x","y","width","height","class","confidence"}]]
    ```

    - **Heron** — `docling-project/docling-layout-heron`, an RT-DETR detector fine-tuned for
      document layout, with a 17-class taxonomy.
    - **DocLayout-YOLO** — `juliozhao/DocLayout-YOLO-DocStructBench`, a YOLOv10 detector.

    Weights download from the Hugging Face hub on first `load()`. `doclayout_yolo` is imported
    lazily, so if it is not installed you will see the error here rather than at import time.
    """
    )
    return


@app.cell
def _(DEVICE):
    import sys
    from pathlib import Path as _P

    # The layout models live in `models/`, a top-level directory of the mote_error repo rather
    # than part of the installed package. Marimo puts the *notebook's* directory on sys.path,
    # not the repo root, so locate the root by walking up and add it explicitly.
    try:
        _start = _P(__file__).resolve().parent
    except NameError:
        _start = _P.cwd()
    for _cand in [_start, *_start.parents]:
        if (_cand / "models" / "docling_heron.py").exists():
            if str(_cand) not in sys.path:
                sys.path.insert(0, str(_cand))
            break
    else:
        raise RuntimeError(
            "Could not find the mote_error repo root (no models/docling_heron.py found "
            f"walking up from {_start}). Run this notebook from inside the repo."
        )

    from models.docling_heron import DoclingLayoutHeron
    from models.doclayout_yolo import DocLayoutYOLO

    heron = DoclingLayoutHeron(device=DEVICE)
    heron.load()

    yolo = DocLayoutYOLO(device=DEVICE)
    yolo.load()

    models = {"heron": heron, "yolo": yolo}
    print("Loaded:", ", ".join(models))
    return (models,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## 3. Predict and score

    We run one inference pass per model and score each page as we go.

    Ground truth and predictions are both boxes, so MOTe is computed exactly, without
    rasterising anything. `result.as_dict()` gives the five scores as a dict, ready for a
    DataFrame row.

    ```python
    gt = GroundTruth.from_boxes(gt_xywh, "xywh", image_size=(w, h), ssu_ids=ssu_ids)
    result = mote(gt, Predictions.from_boxes(pred_xywh, "xywh"))
    ```

    `f1` and `mean_iou` take the annotation dicts directly and give us the instance-matching
    comparison.

    """
    )
    return


@app.cell
def _(GroundTruth, Image, Predictions, f1, mean_iou, mote, np):
    def xywh(dicts):
        return np.array([[d["x"], d["y"], d["width"], d["height"]] for d in dicts], dtype=float).reshape(-1, 4)

    def page_inputs(sample, predictions):
        """The page's GroundTruth and Predictions, and its image size."""
        with Image.open(sample["image_path"]) as _im:
            w, h = _im.size
        anns = sample["annotations"]
        gt = GroundTruth.from_boxes(
            xywh(anns), "xywh", image_size=(w, h), ssu_ids=[int(a["ssu_id"]) for a in anns]
        )
        return gt, Predictions.from_boxes(xywh(predictions), "xywh"), w, h

    def score_page(sample, predictions):
        """Score one page. Returns (metrics_dict, image_width, image_height)."""
        anns = sample["annotations"]
        gt, preds, w, h = page_inputs(sample, predictions)

        return (
            {
                "filename": sample["filename"],
                **mote(gt, preds).as_dict(),  # mote, missing, overlap, trespass, excess
                "mean_iou": mean_iou(predictions, anns),
                "f1_50": f1(predictions, anns),
                "n_gt_boxes": len(anns),
                "n_ssus": len({a["ssu_id"] for a in anns}),
                "n_pred_boxes": len(predictions),
            },
            w,
            h,
        )

    return page_inputs, score_page


@app.cell
def _(Image, np, pd, score_page):
    def run_model(model, model_name, dataset, batch_size=8):
        """One inference pass over the dataset. Returns (scores_df, predictions_df, preds_by_file)."""
        image_paths = [dataset[i]["image_path"] for i in range(len(dataset))]
        all_preds = model.predict_batch(image_paths, batch_size=batch_size)

        score_rows, flat_rows, preds_by_file = [], [], {}
        for idx, preds in enumerate(all_preds):
            sample = dataset[idx]
            metrics, w, h = score_page(sample, preds)
            metrics["model"] = model_name
            score_rows.append(metrics)
            preds_by_file[sample["filename"]] = preds

            # Flat interchange CSV: GT and predictions interleaved, one row per box.
            # Same schema as scripts/export_predictions.py, so notebook 2 can read it.
            base = {
                "filename": sample["filename"],
                "image_path": sample["image_path"],
                "image_width": w,
                "image_height": h,
                "model": model_name,
            }
            for a in sample["annotations"]:
                flat_rows.append(
                    {
                        **base,
                        "source": "gt",
                        "x": a["x"],
                        "y": a["y"],
                        "width": a["width"],
                        "height": a["height"],
                        "class": a["class"],
                        "confidence": a.get("confidence", 1.0),
                        "ssu_id": a["ssu_id"],
                    }
                )
            for p in preds:
                flat_rows.append(
                    {
                        **base,
                        "source": "pred",
                        "x": p["x"],
                        "y": p["y"],
                        "width": p["width"],
                        "height": p["height"],
                        "class": p.get("class"),
                        "confidence": p.get("confidence"),
                        "ssu_id": None,
                    }
                )

        return pd.DataFrame(score_rows), pd.DataFrame(flat_rows), preds_by_file

    return (run_model,)


@app.cell
def _(BATCH_SIZE, PRED_DIR, Path, dataset, models, pd, run_model):
    Path(PRED_DIR).mkdir(parents=True, exist_ok=True)

    scores, predictions, preds_by_model = {}, {}, {}
    for _name, _model in models.items():
        print(f"Running {_name} ...")
        _s, _p, _by_file = run_model(_model, _name, dataset, batch_size=BATCH_SIZE)
        scores[_name], predictions[_name], preds_by_model[_name] = _s, _p, _by_file
        _s.to_csv(f"{PRED_DIR}/ncse_{_name}_scores.csv", index=False)
        _p.to_csv(f"{PRED_DIR}/ncse_{_name}_predictions.csv", index=False)
        print(
            f"  {len(_s)} pages, {(_p.source == 'pred').sum()} predicted boxes "
            f"-> {PRED_DIR}/ncse_{_name}_predictions.csv"
        )

    all_scores = pd.concat(scores.values(), ignore_index=True)
    return all_scores, preds_by_model, scores


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## 4. Dataset-level results

    One row per model, averaged over pages.

    Read the row left to right. **Missing** near 0 means the model covers all semantic elements.
    **Overlap** is when multiple predictions cover the same region. **Trespass** is the boundary 
    error that punishes merging separate articles. **Excess** is prediction spilling onto 
    background.

    Then compare `mote` against `f1_50` and `mean_iou`. Where a model splits SSUs into columns —
    correct pixels, wrong box count — MOTe stays low while F1 falls.
    """
    )
    return


@app.cell
def _(all_scores):
    _cols = [
        "mote",
        "missing",
        "overlap",
        "trespass",
        "excess",
        "mean_iou",
        "f1_50",
        "n_pred_boxes",
    ]
    summary = all_scores.groupby("model")[_cols].mean().round(4)
    summary
    return (summary,)



@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ### MOTe against F1, page by page

    The figure below shows a scatter plot of the performance of the Heron and Yolo models
    across the NCSE test set. Each point represents a single page, with the x-axis showing
    the F1 score at IoU 0.5 and the y-axis showing the MOTe error. As F1 is a score and MOTe
    an error, the dashed line represents agreement between the two (MOTe = 1 − F1). Points
    below the line indicate that MOTe is judging the model more favourably than the F1 score,
    this will mostly be due to granularity differences between the ground truth and the model
    predictions. Points above the line indicate that MOTe is penalising the model for
    Overlap and Trespass errors, which are beyond the scope of the F1 score.
    """
    )
    return


@app.cell
def _(all_scores, plt):
    _fig, _ax = plt.subplots(figsize=(6, 6))
    for _name, _grp in all_scores.groupby("model"):
        _ax.scatter(_grp["f1_50"], _grp["mote"], label=_name, alpha=0.75, s=45)
    _ax.plot([0, 1], [1, 0], "k--", linewidth=1, label="MOTe = 1 − F1")
    _ax.set_xlabel("F1 @ IoU 0.5")
    _ax.set_ylabel("MOTe error")
    _ax.set_title("MOTe vs F1, one point per page")
    _ax.legend()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## 5. Visualise where the pixels went

    While the MOTe error provides a quantitative measure of layout quality, it can still
    be useful to visualise the errors as they appear on the page.
    This code block produce an image showing the predictions across each image in the dataset,
    this can be valuable for detailed model debugging. The colour maps is described below

    | colour | state | meaning |
    |---|---|---|
    | green | covered | GT pixels correctly predicted |
    | amber | overlap | GT pixels claimed more than once |
    | red | trespass | prediction pulled in pixels from another SSU |
    | purple | overlap + trespass | both at once |
    | grey | missing | GT pixels no prediction reached |
    | blue | excess | prediction landed on background |

    `result.plot(image)` draws the states on a canvas capped at 2000px on the long side, and
    resizes the image to match. Colours are fixed, so figures are directly comparable across
    models. Output goes to one folder per model.
    """
    )
    return


@app.cell
def _(FIG_DIR, Image, Path, mote, np, page_inputs, plt):
    def render_page(sample, predictions, title, out_path=None):
        """Render the MOTe pixel-state overlay for one page."""
        gt, preds, _, _ = page_inputs(sample, predictions)
        with Image.open(sample["image_path"]) as _im:
            img = np.array(_im.convert("RGB"))

        fig, ax = plt.subplots(figsize=(9, 12))
        patches = mote(gt, preds).plot(img, ax=ax)  # the image is resized to the canvas
        ax.legend(handles=patches, loc="upper right", fontsize=9, framealpha=0.9)
        ax.set_title(title)
        ax.axis("off")

        if out_path is not None:
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_path, dpi=150, bbox_inches="tight")
        return fig

    def render_model(model_name, dataset, preds_by_file, scores_df, limit=None):
        """Render every page for one model into FIG_DIR/<model_name>/."""
        out_dir = Path(FIG_DIR) / model_name
        out_dir.mkdir(parents=True, exist_ok=True)
        by_filename = scores_df.set_index("filename")["mote"].to_dict()

        n = len(dataset) if limit is None else min(limit, len(dataset))
        figs = []
        for i in range(n):
            sample = dataset[i]
            stem = Path(sample["filename"]).stem
            title = (
                f"{model_name} — {sample['filename']}\n"
                f"MOTe = {by_filename.get(sample['filename'], float('nan')):.3f}"
            )
            fig = render_page(
                sample,
                preds_by_file[sample["filename"]],
                title,
                out_path=out_dir / f"{stem}_mote.png",
            )
            figs.append(fig)
            plt.close(fig)
        print(f"{model_name}: wrote {n} figures to {out_dir}")
        return figs

    return render_model, render_page


@app.cell
def _(FIG_DIR, N_FIGURES, dataset, models, preds_by_model, render_model, scores):
    for _name in models:
        render_model(
            _name,
            dataset,
            preds_by_model[_name],
            scores[_name],
            limit=N_FIGURES,
        )
    print(f"\nOne folder per model under {FIG_DIR}/")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ### Inspect a single page side by side

    The same page under both models. When viewing the images it is worth considering how
    the different combinations of error impact your own interpretation of "good" and "bad".
    """
    )
    return


@app.cell
def _(dataset, models, preds_by_model, render_page):
    _idx = 0
    _sample = dataset[_idx]
    [
        render_page(
            _sample,
            preds_by_model[_name][_sample["filename"]],
            f"{_name} — {_sample['filename']}",
        )
        for _name in models
    ]
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## What we produced

    In `outputs/predictions/`:

    - `ncse_{model}_scores.csv` — per page: `mote, missing, overlap, trespass, excess,
      mean_iou, f1_50` and box counts.
    - `ncse_{model}_predictions.csv` — flat box table, GT and predictions interleaved
      (`source ∈ {gt, pred}`). **Notebook 2 reads this file.**

    In `outputs/figures/{model}/` — one MOTe pixel-state image per page.

    ---

    MOTe has told us how well each model parsed the page. It says nothing
    about the quality of the text extraction. 
 
    Continue to **`Tutorial_2_the_CEV.py`**, which loads these predictions, runs two OCR engines,
    and uses MOTe together with SpACER to attribute the main source of error to either the 
    parsing model or the OCR engine.
    """
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ---

    ## The papers

    MOTe and the SSU framework are described in full here:

    - **MOTe** — Bourne, Simbeye and Govia, *MOTe Error: A Decomposable Framework for
      Evaluating Document Layout Analysis Models*. [https://arxiv.org/abs/2603.12718](https://arxiv.org/abs/2603.12718)

    The companion metric for the OCR stage, used in Tutorial 2:

    - **CEV** — Bourne, Simbeye and Nockels, *The Character Error Vector: Decomposable errors
      for page-level OCR evaluation*. [https://arxiv.org/abs/2604.06160](https://arxiv.org/abs/2604.06160)
    """
    )
    return


if __name__ == "__main__":
    app.run()
