"""The HexEdge logos for the coach page, derived from ``brand/`` (the source of truth; never edit the copies).

* ``static/logo-on-core.svg``: ``brand/synapse-logo-dark.svg`` recoloured for the header, which sits on
  the violet core gradient (#36137a -> #57a0ff). The mark's violet (#6262ff) would vanish there, so the
  mark and the wordmark become paper (#fffdf6); the gold accents (#ffb511) stay.
* ``static/icon.svg``: ``brand/synapse-icon.svg`` unchanged (ink background), the favicon.

``python -m hexedge_coach brand`` rewrites both; a test checks they still match the sources.
"""

from __future__ import annotations

from pathlib import Path

from .config import ROOT

BRAND = ROOT.parent / "brand"
STATIC = Path(__file__).parent / "static"

PAPER = "#fffdf6"
ON_CORE = {"#6262ff": PAPER, "#f3f0ff": PAPER}          # violet mark + light wordmark -> paper; gold stays

ASSETS = {  # static name -> (brand source, colour map)
    "logo-on-core.svg": ("synapse-logo-dark.svg", ON_CORE),
    "icon.svg": ("synapse-icon.svg", {}),
}


def derive(src: str, colours: dict[str, str]) -> str:
    out = src
    for a, b in colours.items():
        if a not in out.lower():
            raise ValueError(f"colour {a} not in the brand file: the logo changed, check the recolour map")
        out = out.replace(a, b).replace(a.upper(), b)
    return out


def expected() -> dict[str, str]:
    return {name: derive((BRAND / src).read_text(encoding="utf-8"), cmap) for name, (src, cmap) in ASSETS.items()}


def sync() -> list[Path]:
    written = []
    for name, svg in expected().items():
        f = STATIC / name
        if not f.exists() or f.read_text(encoding="utf-8") != svg:
            f.write_text(svg, encoding="utf-8")
            written.append(f)
    return written
