"""Deterministic SVG -> PNG (cairosvg) at a fixed size."""
from __future__ import annotations

from pathlib import Path

from .config import CANVAS_H, CANVAS_W


def svg_to_png(svg_path: str | Path, png_path: str | Path | None = None,
               width: int = CANVAS_W, height: int = CANVAS_H) -> bytes:
    import cairosvg                      # lazy: needs the native Cairo library, which Windows often lacks
    data = cairosvg.svg2png(bytestring=Path(svg_path).read_bytes(),
                            output_width=width, output_height=height)
    if png_path is not None:
        Path(png_path).parent.mkdir(parents=True, exist_ok=True)
        Path(png_path).write_bytes(data)
    return data
