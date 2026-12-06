# Granite Docling DocLang output (one page)

`0015_p015.dclg`: the raw DocLang that `ibm-granite/granite-docling-v2-2b`
produced for one full page of *The Spiritualist* (3 December 1869, p. 15),
unchanged. The model was run with vLLM at temperature 0 on the 2479 x 3508
scan. Its `<location>` values sit on DocLang's default 512 x 512 grid, so
read it with `image_size=(2479, 3508)`.

The page image comes from the National Library of Scotland's open data (No
Known Copyright). Used by `tests/test_doclang.py`.
