"""Shared constants, the render-parameter dataclass and the pydantic spec models."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from pydantic import BaseModel, Field

CANVAS_W = 800
CANVAS_H = 500
POOL_N = 16          # every seed produces a 16-category base dataset; charts show a prefix of it
BASE_N = 5           # baseline chart shows 5 categories
TARGET_POOL = 5      # question targets are always drawn from the first 5 categories
QTYPES = ("read_value", "compare", "count_above")
CHART_TYPES = ("bar", "line")


@dataclass
class RenderParams:
    """Everything the drawing code needs. Defaults ARE the baseline chart."""
    font_size: float = 16
    bar_gap: float = 0.5            # gap as a fraction of bar width
    n_categories: int = BASE_N
    rotate_labels: bool = False
    axis_trunc_frac: float = 0.0    # y-axis starts at frac * min(value), rounded down to a tick
    gridlines: str = "none"         # none | light | dense
    distractor: bool = False        # second, irrelevant data series
    data_labels: str = "all"        # all | half | none


class QuestionSpec(BaseModel):
    question_id: str
    qtype: str                      # read_value | compare | count_above
    targets: list[str]
    threshold: Optional[float] = None
    with_diff: bool = False
    prompt: str
    answer_format: str              # number | label | integer

    def verifier_view(self) -> dict:
        """The ONLY thing the verifier is told about a question."""
        return {"type": self.qtype, "targets": list(self.targets), "threshold": self.threshold}


class ChartSpec(BaseModel):
    chart_id: str
    seed: int
    chart_type: str
    factors: dict[str, int] = Field(default_factory=dict)
    categories: list[str]           # full 16-category pool
    values: list[float]
    distractor: list[float]
    decimals: int
    shown_n: int
    baseline_labels: str = "all"     # 'all' or 'none': whether the BASELINE chart prints values on the marks
    axis: dict
    question: Optional[QuestionSpec] = None
    intended: Optional[dict] = None  # generator-side expected answer (verifier never reads this)
