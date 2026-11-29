"""Difficulty-factor registry.

A factor = one knob with an ordered ladder of levels (index 0 is ALWAYS the baseline).
Adding a factor needs one entry here (its ``apply`` hook sets fields on RenderParams) plus one
drawing hook in ``generator.py`` that honours the new RenderParams field.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from .config import RenderParams


@dataclass(frozen=True)
class Factor:
    name: str
    levels: tuple
    labels: tuple
    apply: Callable[[RenderParams, Any], None]
    description: str = ""
    chart_types: tuple = ("bar", "line")      # chart types on which the factor changes the image

    @property
    def n_levels(self) -> int:
        return len(self.levels)


def _attr(name: str):
    return lambda p, v: setattr(p, name, v)


def _clutter(p: RenderParams, v) -> None:
    p.n_categories, p.rotate_labels = v


def _grid(p: RenderParams, v: str) -> None:
    p.gridlines = "dense" if v.startswith("dense") else v
    p.distractor = v == "dense+distractor"


REGISTRY: dict[str, Factor] = {}


def register(f: Factor) -> Factor:
    REGISTRY[f.name] = f
    return f


register(Factor("bar_gap", (0.5, 0.3, 0.15, 0.05, 0.0),
                ("0.5", "0.3", "0.15", "0.05", "0.0"), _attr("bar_gap"),
                "gap between bars as a fraction of bar width", chart_types=("bar",)))
register(Factor("label_clutter", ((5, False), (8, False), (12, False), (16, False), (16, True)),
                ("5 cats", "8 cats", "12 cats", "16 cats", "16 cats rotated"), _clutter,
                "number of categories / label density; rotated labels at the top level"))
register(Factor("font_size", (16, 12, 9, 7, 5), ("16px", "12px", "9px", "7px", "5px"),
                _attr("font_size"), "font size of tick, category and data labels"))
register(Factor("axis_truncation", (0.0, 0.2, 0.4, 0.6), ("0%", "20%", "40%", "60%"),
                _attr("axis_trunc_frac"), "y-axis starts at this fraction of the minimum value"))
register(Factor("gridlines", ("none", "light", "dense", "dense+distractor"),
                ("none", "light", "dense", "dense+distractor"), _grid,
                "gridline density, top level adds a distractor second data series"))
register(Factor("data_labels", ("all", "half", "none"), ("all", "half", "none"),
                _attr("data_labels"), "how many bars/points carry a printed value"))

FACTORS = REGISTRY


def apply_factors(factors: dict[str, int]) -> RenderParams:
    """Baseline params with the given {factor: level_index} applied. Missing = baseline."""
    p = RenderParams()
    for name, lvl in factors.items():
        if name not in REGISTRY:
            raise KeyError(f"unknown factor {name!r}")
        f = REGISTRY[name]
        if not 0 <= lvl < f.n_levels:
            raise ValueError(f"{name}: level {lvl} out of range 0..{f.n_levels - 1}")
        f.apply(p, f.levels[lvl])
    return p


def canonical(factors: dict[str, int]) -> dict[str, int]:
    """Drop level-0 entries (they equal the baseline) and sort."""
    return {k: int(v) for k, v in sorted(factors.items()) if v}


def level_label(factor: str, level: int) -> str:
    return REGISTRY[factor].labels[level]
