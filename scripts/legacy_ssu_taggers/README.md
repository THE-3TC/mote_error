# Legacy SSU taggers

The heuristic taggers used to build the ground truth in the experiments:

- `page_ssu_tagger.py`: PAGE XML, from reading order, region types and columns.
  Writes `custom="structure {type:ssu; id:...;}"` on each `TextRegion`.
- `alto_ssu_tagger.py`: Transkribus ALTO, detecting headings from typography
  (capitals, centring, height). Writes an `SSU` attribute on each `TextLine`.
  The Spiritualist ground truth was made with it.

They are kept here so the published results can be reproduced. The library's
`mote_error.tag_ssus` replaces them: it works on any reader's output and uses
only explicit classes, never detected ones, so its groupings differ (every
class is its own SSU).

Run their tests with `pytest scripts/legacy_ssu_taggers`.
