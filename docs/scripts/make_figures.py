"""Make the docs' figures from the bundled data. Run before ``mkdocs build``.

Figures go in ``docs/images/generated/`` (not committed), so they always
show what the installed library computes.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from mote_error import load_spiritualist_example, mote  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "images" / "generated"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    example = load_spiritualist_example()
    gt = example.regions.to_ground_truth()
    for name, page in example.predictions.items():
        fig = mote(gt, page.to_predictions()).plot(example.image)
        fig.savefig(OUT / f"spiritualist_p15_{name}.png", dpi=110, bbox_inches="tight")
    fig = mote(gt, example.synthetic).plot(example.image)
    fig.savefig(OUT / "spiritualist_p15_synthetic.png", dpi=130, bbox_inches="tight")
    print(f"figures written to {OUT}")


if __name__ == "__main__":
    main()
