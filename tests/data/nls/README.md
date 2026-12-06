# National Library of Scotland METS/ALTO (one issue, one page)

From the NLS Data Foundry dataset "The Spiritualist" (National Library of
Scotland, 2019; No Known Copyright, https://rightsstatements.org/page/NKC/1.0/):

- `135908743-mets.xml`: one issue's METS file, unchanged. It links 24 pages;
  only the first page's ALTO is kept here.
- `alto/136998982.34.xml`: that page's ALTO, unchanged. Written by pdfalto
  0.1, with `TextLine`s straight in the `PrintSpace` and no `TextBlock`s.

Used by `tests/test_mets.py`. The METS links a remote non-ALTO OCR XML
before the local ALTO, and has no logical structMap.
