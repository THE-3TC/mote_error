"""Griffe extension: turn the docstrings' Sphinx roles into mkdocstrings links.

The docstrings are Google style but use Sphinx roles (``:func:`~mote_error.mote```,
``:class:`TextRegions```). This rewrites each role, as the docs are built, into
an optional autorefs cross-reference: a link where the target is documented,
plain code where it is not. The source is not changed.
"""

import re
from typing import Any

import griffe

_ROLE = re.compile(r":(?:func|class|meth|attr|mod|data|obj|exc):`(~?)([\w.]+)(?:\(\))?`")
_PACKAGE = "mote_error"


def _replace(match: "re.Match[str]") -> str:
    short, target = match.group(1) == "~", match.group(2)
    identifier = target if target.startswith(_PACKAGE) else f"{_PACKAGE}.{target}"
    text = target.rsplit(".", 1)[-1] if short else target
    return f'<autoref identifier="{identifier}" optional><code>{text}</code></autoref>'


def _rewrite(obj: Any) -> None:
    if obj.is_alias:
        return
    if obj.docstring is not None:
        value = _ROLE.sub(_replace, obj.docstring.value)
        obj.docstring.value = value.replace("\\ ", "")  # "``TextLine``\ s" -> "``TextLine``s"
    for member in obj.members.values():
        _rewrite(member)


class SphinxRoles(griffe.Extension):
    def on_package(self, *, pkg: Any, **kwargs: Any) -> None:
        _rewrite(pkg)
