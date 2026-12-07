"""
mote_error: decomposable metrics for document understanding pipelines.

- :func:`mote`: the MOTe error (Missing, Overlap, Trespass, plus Excess) of a
  predicted layout.
- :func:`cev`: the Character Error Vector of an OCR pipeline, split into
  parsing, OCR and interaction components.
- :func:`cpe`: the Character Parsing Error, the exact character cost of a
  layout, when character positions are available.

Convert your data with the ``from_*`` constructors on :class:`GroundTruth`,
:class:`GroundTruthChars` and :class:`Predictions`, or read PAGE, ALTO, METS
and DocLang files with :func:`read_page_xml`, :func:`read_alto`,
:func:`read_mets` and :func:`read_doclang`, and infer SSUs from their classes with :func:`tag_ssus`. The array-level toolkit is in
:mod:`mote_error.core`.
"""

__version__ = "0.4.0"

from .inputs import GroundTruth, GroundTruthChars, Predictions
from .evaluation import mote, cpe, cev, page_coverage, MOTeResult, CEVResult, PageCoverageResult
from .readers import (
    read_alto,
    read_alto_pages,
    read_doclang,
    read_doclang_pages,
    read_mets,
    read_mets_pages,
    read_page_xml,
    TextRegions,
)
from .tagging import tag_ssus
from .writers import write_alto, write_doclang, write_page_xml
from .chars import words_to_chars
from .types import CPEResult, MaskInstance
from .dataset import load_limerick_example, load_spiritualist_example, reconstruct_text, spiritualist_files

__all__ = [
    "mote",
    "cpe",
    "cev",
    "page_coverage",
    "PageCoverageResult",
    "GroundTruth",
    "GroundTruthChars",
    "Predictions",
    "read_alto",
    "read_alto_pages",
    "read_mets",
    "read_mets_pages",
    "read_doclang",
    "read_doclang_pages",
    "read_page_xml",
    "tag_ssus",
    "write_page_xml",
    "write_alto",
    "words_to_chars",
    "write_doclang",
    "TextRegions",
    "MOTeResult",
    "CPEResult",
    "CEVResult",
    "MaskInstance",
    "load_limerick_example",
    "load_spiritualist_example",
    "spiritualist_files",
    "reconstruct_text",
]
