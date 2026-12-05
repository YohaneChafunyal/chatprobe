"""Synthetic chart generation: base dataset + direct SVG drawing (no matplotlib).

generate(seed, chart_type, factors) -> (svg_path, spec_path), byte-reproducible.

How factors that change the data layout are handled
---------------------------------------------------
Every seed yields a 16-category base dataset. A chart shows its first ``n_categories``
(5 at baseline; label_clutter raises it to 8/12/16). Questions only ever target the first 5
categories, so target values and answers are identical across all label_clutter levels. The
y-axis is recomputed from the visible data (as a real plotting tool would), which is part of
the clutter effect.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .config import (CANVAS_H, CANVAS_W, POOL_N, ChartSpec, QuestionSpec, RenderParams)
from .factors import apply_factors, canonical
from .questions import expected_answer

POOLS = {
    "cities": ["Lima", "Oslo", "Rome", "Doha", "Kyiv", "Baku", "Riga", "Bern",
               "Lyon", "Graz", "Pune", "Nara", "Cebu", "Lviv", "Faro", "Linz"],
    "products": ["Bolt", "Nail", "Gear", "Lamp", "Cord", "Hook", "Pipe", "Wire",
                 "Dial", "Disc", "Fuse", "Knob", "Pump", "Rope", "Seal", "Tape"],
    "regions": [f"R-{i:02d}" for i in range(1, 17)],
}
COLOR = "#4472c4"
DISTRACTOR_COLOR = "#ed7d31"
LEFT, RIGHT, TOP = 70.0, 780.0, 55.0


def base_dataset(seed: int) -> dict:
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    names = list(POOLS)
    pool = POOLS[names[int(rng.integers(0, len(names)))]]
    labels = [pool[i] for i in rng.permutation(POOL_N)]
    decimals = int(rng.integers(0, 2))
    values = [float(v) for v in np.round(rng.uniform(40, 100, POOL_N), decimals)]
    distractor = [float(v) for v in np.round(rng.uniform(40, 100, POOL_N), decimals)]
    return {"categories": labels, "values": values, "distractor": distractor, "decimals": decimals}


def nice_step(raw: float) -> float:
    exp = math.floor(math.log10(raw))
    f = raw / 10 ** exp
    for m in (1, 2, 2.5, 5, 10):
        if f <= m + 1e-12:
            return m * 10 ** exp
    return 10 * 10 ** exp


def compute_axis(values: list[float], trunc_frac: float, target_ticks: int = 6) -> dict:
    if trunc_frac > 0:
        target_ticks = 9        # finer ticks so a truncated axis really starts above zero
    vmax, vmin = max(values), min(values)
    start_raw = trunc_frac * vmin
    step = nice_step((vmax - start_raw) / target_ticks)
    amin = math.floor(start_raw / step + 1e-9) * step
    amax = math.ceil(vmax / step - 1e-9) * step
    if amax - vmax < 0.02 * (amax - amin):
        amax += step
    return {"min": round(amin, 6), "max": round(amax, 6), "step": round(step, 6)}


def make_chart_id(chart_type: str, seed: int, qtype: str | None, factors: dict[str, int],
                  baseline_labels: str = "all") -> str:
    f = canonical(factors)
    tag = "+".join(f"{k}{v}" for k, v in f.items()) or "base"
    suffix = "-nolabels" if baseline_labels == "none" else ""
    return f"{chart_type}-s{seed}-{(qtype or 'plain')}-{tag}{suffix}"


def _n(x: float) -> str:
    return f"{x:.2f}"


def _g(x: float) -> str:
    return f"{x:g}"


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _fmt_tick(v: float, step: float) -> str:
    return f"{v:.1f}" if abs(step - round(step)) > 1e-9 else f"{v:.0f}"


def draw_svg(chart_type: str, cats: list[str], vals: list[float], dis: list[float],
             params: RenderParams, axis: dict, decimals: int,
             threshold: float | None) -> str:
    W, H = CANVAS_W, CANVAS_H
    bottom = H - (100.0 if params.rotate_labels else 70.0)
    amin, amax, step = axis["min"], axis["max"], axis["step"]
    fs = params.font_size

    def ypix(v: float) -> float:
        return bottom - (v - amin) / (amax - amin) * (bottom - TOP)

    n = len(cats)
    slot = (RIGHT - LEFT) / n
    centers = [LEFT + slot * (i + 0.5) for i in range(n)]
    o: list[str] = []
    o.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
             f'viewBox="0 0 {W} {H}" font-family="DejaVu Sans, Arial, sans-serif">')
    o.append(f'<rect class="bg" x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>')
    o.append(f'<text class="title" x="{W // 2}" y="30" font-size="18" text-anchor="middle" '
             f'fill="#222222">Values by category</text>')

    n_ticks = int(round((amax - amin) / step))
    tick_vals = [round(amin + k * step, 6) for k in range(n_ticks + 1)]

    # gridlines (behind everything)
    if params.gridlines in ("light", "dense"):
        gvals = tick_vals if params.gridlines == "light" else \
            [round(amin + k * step / 2, 6) for k in range(2 * n_ticks + 1)]
        col, sw = ("#e3e3e3", "1") if params.gridlines == "light" else ("#cccccc", "0.6")
        for gv in gvals:
            y = _n(ypix(gv))
            o.append(f'<line class="grid" x1="{_n(LEFT)}" y1="{y}" x2="{_n(RIGHT)}" y2="{y}" '
                     f'stroke="{col}" stroke-width="{sw}"/>')

    # axes + calibration ticks
    o.append(f'<line class="axis" x1="{_n(LEFT)}" y1="{_n(TOP)}" x2="{_n(LEFT)}" y2="{_n(bottom)}" stroke="#333333" stroke-width="1"/>')
    o.append(f'<line class="axis" x1="{_n(LEFT)}" y1="{_n(bottom)}" x2="{_n(RIGHT)}" y2="{_n(bottom)}" stroke="#333333" stroke-width="1"/>')
    for tv in tick_vals:
        y = ypix(tv)
        o.append(f'<line class="ytick" x1="{_n(LEFT - 6)}" y1="{_n(y)}" x2="{_n(LEFT)}" y2="{_n(y)}" stroke="#333333" stroke-width="1"/>')
        o.append(f'<text class="ytick-label" x="{_n(LEFT - 10)}" y="{_n(y + 0.35 * fs)}" '
                 f'font-size="{_g(fs)}" text-anchor="end" fill="#333333">{_fmt_tick(tv, step)}</text>')

    # data marks
    if chart_type == "bar":
        bar_w = slot / (1.0 + params.bar_gap)
        for i, v in enumerate(vals):
            y = ypix(v)
            o.append(f'<rect class="bar" data-series="0" x="{_n(centers[i] - bar_w / 2)}" y="{_n(y)}" '
                     f'width="{_n(bar_w)}" height="{_n(bottom - y)}" fill="{COLOR}" stroke="#ffffff" stroke-width="0.6"/>')
    else:
        pts = " ".join(f"{_n(c)},{_n(ypix(v))}" for c, v in zip(centers, vals))
        o.append(f'<polyline class="line" points="{pts}" fill="none" stroke="{COLOR}" stroke-width="2"/>')
        for c, v in zip(centers, vals):
            o.append(f'<circle class="point" cx="{_n(c)}" cy="{_n(ypix(v))}" r="4" fill="{COLOR}"/>')

    if params.distractor:
        dv = [min(max(v, amin), amax) for v in dis[:n]]
        pts = " ".join(f"{_n(c)},{_n(ypix(v))}" for c, v in zip(centers, dv))
        o.append(f'<polyline class="distractor" points="{pts}" fill="none" stroke="{DISTRACTOR_COLOR}" stroke-width="2"/>')
        for c, v in zip(centers, dv):
            o.append(f'<circle class="distractor-point" cx="{_n(c)}" cy="{_n(ypix(v))}" r="3" fill="{DISTRACTOR_COLOR}"/>')

    # data labels
    if params.data_labels != "none":
        for i, v in enumerate(vals):
            if params.data_labels == "half" and i % 2 == 1:
                continue
            txt = f"{v:.1f}" if decimals else f"{v:.0f}"
            dy = -4 if chart_type == "bar" else -9
            o.append(f'<text class="datalabel" x="{_n(centers[i])}" y="{_n(ypix(v) + dy)}" '
                     f'font-size="{_g(fs)}" text-anchor="middle" fill="#222222">{txt}</text>')

    # category labels
    for i, c in enumerate(cats):
        if params.rotate_labels:
            x, y = _n(centers[i]), _n(bottom + 12)
            o.append(f'<text class="xlabel" x="{x}" y="{y}" font-size="{_g(fs)}" text-anchor="end" '
                     f'transform="rotate(-45 {x} {y})" fill="#333333">{_esc(c)}</text>')
        else:
            o.append(f'<text class="xlabel" x="{_n(centers[i])}" y="{_n(bottom + fs + 6)}" '
                     f'font-size="{_g(fs)}" text-anchor="middle" fill="#333333">{_esc(c)}</text>')

    # threshold line (count_above)
    if threshold is not None:
        y = ypix(threshold)
        o.append(f'<line class="threshold" x1="{_n(LEFT)}" y1="{_n(y)}" x2="{_n(RIGHT)}" y2="{_n(y)}" '
                 f'stroke="#d62728" stroke-width="1.5" stroke-dasharray="6,4"/>')
        o.append(f'<text class="threshold-label" x="{_n(RIGHT - 4)}" y="{_n(y - 5)}" font-size="12" '
                 f'text-anchor="end" fill="#d62728">{_g(threshold)}</text>')
    o.append("</svg>")
    return "\n".join(o) + "\n"


def generate(seed: int, chart_type: str, factors: dict[str, int] | None = None,
             question: QuestionSpec | None = None, out_dir: str | Path = "data/charts",
             baseline_labels: str = "all") -> tuple[Path, Path]:
    """Write <chart_id>.svg and <chart_id>.json; same arguments -> byte-identical files.

    baseline_labels='none' draws the baseline (and every factor chart except the data_labels factor)
    WITHOUT printed values, so a model must estimate from the axis instead of reading a number."""
    if baseline_labels not in ("all", "none"):
        raise ValueError("baseline_labels must be 'all' or 'none'")
    if chart_type not in ("bar", "line"):
        raise ValueError(f"unknown chart type {chart_type!r}")
    factors = canonical(factors or {})
    params = apply_factors(factors)
    if baseline_labels == "none" and "data_labels" not in factors:
        params.data_labels = "none"
    ds = base_dataset(seed)
    n = params.n_categories
    cats, vals = ds["categories"][:n], ds["values"][:n]
    axis = compute_axis(vals, params.axis_trunc_frac)
    thr = question.threshold if question is not None else None
    svg = draw_svg(chart_type, cats, vals, ds["distractor"], params, axis, ds["decimals"], thr)

    cid = make_chart_id(chart_type, seed, question.qtype if question else None, factors, baseline_labels)
    intended = None
    if question is not None:
        intended = {"type": question.qtype,
                    "answer": expected_answer(question, ds["categories"], ds["values"]),
                    "tolerance": axis["step"] / 2.0}
    spec = ChartSpec(chart_id=cid, seed=int(seed), chart_type=chart_type, factors=factors,
                     categories=ds["categories"], values=ds["values"], distractor=ds["distractor"],
                     decimals=ds["decimals"], shown_n=n, baseline_labels=baseline_labels, axis=axis, question=question,
                     intended=intended)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    svg_path, spec_path = out / f"{cid}.svg", out / f"{cid}.json"
    svg_path.write_text(svg, encoding="utf-8")
    spec_path.write_text(json.dumps(spec.model_dump(), sort_keys=True, indent=1), encoding="utf-8")
    return svg_path, spec_path
