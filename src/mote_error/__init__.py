"""
mote_error: decomposable metrics for document understanding pipelines.

- :func:`mote`: the MOTe error (Missing, Overlap, Trespass, plus Excess) of a
  predicted layout.
- :func:`cev`: the Character Error Vector of an OCR pipeline, split into
  parsing, OCR and interaction components.
- :func:`cpe`: the Character Parsing Error, the exact character cost of a
  layout, when character positions are available.

Convert your data with the ``from_*`` constructors on :class:`GroundTruth`,
:class:`GroundTruthChars` and :class:`Predictions`. The array-level toolkit is
in :mod:`mote_error.core`.
"""

__version__ = "0.3.0"

from .inputs import GroundTruth, GroundTruthChars, Predictions
from .evaluation import mote, cpe, cev, MOTeResult, CEVResult
from .types import CPEResult, MaskInstance
from .dataset import load_limerick_example, reconstruct_text

__all__ = [
    "mote",
    "cpe",
    "cev",
    "GroundTruth",
    "GroundTruthChars",
    "Predictions",
    "MOTeResult",
    "CPEResult",
    "CEVResult",
    "MaskInstance",
    "load_limerick_example",
    "reconstruct_text",
]
