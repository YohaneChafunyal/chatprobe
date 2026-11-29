"""STANDALONE SVG-only answer recovery. Imports nothing from the rest of chartprobe.

Input : an SVG path + a question view {"type", "targets", "threshold"}.
Output: VerifyResult(status ok|rejected, reason, answer, tolerance, calibration residual, ...).
``cross_check`` is the only place that reads the spec JSON (to compare, never to recover).
"""
from __future__ import annotations

import json
import re
import statistics
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

RESIDUAL_FRAC = 0.005       # max calibration residual, as a fraction of axis range
THRESHOLD_FRAC = 0.02       # min |value - threshold|, as a fraction of axis range
GRID_PX = 1.0               # pixel window for the gridline-midpoint ambiguity rule


class CrossCheckError(AssertionError):
    """Verifier and generator disagree: a bug, never to be ignored."""


class _Reject(Exception):
    pass


@dataclass
class VerifyResult:
    status: str
    reason: str = ""
    answer: Any = None
    tolerance: float | None = None
    residual: float | None = None
    axis_range: float | None = None
    tick_interval: float | None = None
    chart_kind: str | None = None
    values: dict = field(default_factory=dict)
    difference: float | None = None
    threshold_value: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _num(s: str) -> float:
    return float(s.replace("\u2212", "-").replace(",", "").strip())


def _fl(el, key, default=None):
    v = el.get(key)
    return float(v) if v is not None else default


def _text(el) -> str:
    return "".join(el.itertext()).strip()


def _index(path) -> dict:
    root = ET.parse(str(path)).getroot()
    idx: dict[tuple[str, str], list] = {}
    for el in root.iter():
        for c in (el.get("class") or "").split():
            idx.setdefault((_local(el.tag), c), []).append(el)
    return idx


def _calibrate(idx) -> dict:
    ticks = idx.get(("line", "ytick"), [])
    labels = idx.get(("text", "ytick-label"), [])
    if len(ticks) < 2 or len(labels) < 2:
        raise _Reject(f"fewer than two ticks found ({len(ticks)} ticks, {len(labels)} labels)")
    if len(ticks) != len(labels):
        raise _Reject("tick / tick-label count mismatch")
    ty = sorted((_fl(t, "y1") + _fl(t, "y2")) / 2 for t in ticks)
    lab = sorted(((_fl(l, "y") - 0.35 * _fl(l, "font-size", 12), _num(_text(l))) for l in labels))
    ys, vs = [], []
    spacing = min(b - a for a, b in zip(ty, ty[1:])) if len(ty) > 1 else 1.0
    for y, (ly, v) in zip(ty, lab):
        if abs(ly - y) > 0.8 * spacing:
            raise _Reject("tick label not adjacent to its tick")
        ys.append(y)
        vs.append(v)
    a, b = np.polyfit(ys, vs, 1)
    resid = float(max(abs(a * y + b - v) for y, v in zip(ys, vs)))
    rng = max(vs) - min(vs)
    if rng <= 0:
        raise _Reject("degenerate axis range")
    if resid > RESIDUAL_FRAC * rng:
        raise _Reject(f"calibration residual {resid:.4g} > {RESIDUAL_FRAC:.1%} of axis range")
    sv = sorted(vs)
    diffs = [y - x for x, y in zip(sv, sv[1:])]
    return {"a": float(a), "b": float(b), "resid": resid, "range": rng,
            "min_tick": min(diffs), "step": statistics.median(diffs), "tick_ys": ys}


def _items(idx) -> tuple[str, list[tuple[float, float, float]]]:
    """-> (kind, [(cx, y_pixel, ...)]) from geometry only."""
    bars = idx.get(("rect", "bar"), [])
    pts = idx.get(("circle", "point"), [])
    if bars:
        return "bar", sorted((_fl(r, "x") + _fl(r, "width") / 2, _fl(r, "y")) for r in bars)
    if pts:
        return "line", sorted((_fl(c, "cx"), _fl(c, "cy")) for c in pts)
    raise _Reject("no data marks (rect.bar / circle.point) found")


def _labels(idx) -> list[dict]:
    out = []
    for t in idx.get(("text", "xlabel"), []):
        out.append({"text": _text(t), "x": _fl(t, "x"), "fs": _fl(t, "font-size", 12),
                    "rot": "rotate" in (t.get("transform") or "")})
    return sorted(out, key=lambda d: d["x"])


def _match(items, labels, targets) -> dict[str, float]:
    """Return label -> pixel y, matched by x proximity; reject ambiguity involving targets."""
    from collections import Counter
    cnt = Counter(l["text"] for l in labels)
    for t in targets:
        if t not in cnt:
            raise _Reject(f"target label {t!r} not found")
        if cnt[t] > 1:
            raise _Reject(f"target label {t!r} is duplicated")
    # overlap check around target labels
    for i, l in enumerate(labels):
        if l["text"] not in targets:
            continue
        for j in (i - 1, i + 1):
            if not 0 <= j < len(labels):
                continue
            m = labels[j]
            d = abs(l["x"] - m["x"])
            if l["rot"] or m["rot"]:
                need = 1.0 * max(l["fs"], m["fs"])
            else:
                need = 0.5 * 0.6 * (l["fs"] * len(l["text"]) + m["fs"] * len(m["text"]))
            if d < need:
                raise _Reject(f"label {l['text']!r} overlaps neighbour {m['text']!r}")
    if len(items) != len(labels):
        raise _Reject(f"{len(items)} data marks vs {len(labels)} category labels")
    xs = [l["x"] for l in labels]
    spacing = statistics.median(b - a for a, b in zip(xs, xs[1:])) if len(xs) > 1 else 1e9
    chosen = []
    for cx, _ in items:
        k = min(range(len(xs)), key=lambda q: abs(xs[q] - cx))
        if abs(xs[k] - cx) > 0.5 * spacing:
            raise _Reject("data mark not close enough to any category label")
        chosen.append(k)
    if len(set(chosen)) != len(chosen):
        raise _Reject("data marks cannot be matched uniquely to category labels")
    return {labels[k]["text"]: items[n][1] for n, k in enumerate(chosen)}


def _verify(path, question: dict, tol_frac: float) -> VerifyResult:
    idx = _index(path)
    cal = _calibrate(idx)
    a, b = cal["a"], cal["b"]
    val = lambda py: a * py + b
    kind, items = _items(idx)
    labels = _labels(idx)
    qtype = question["type"]
    targets = list(question.get("targets") or [])
    if qtype == "count_above" and not targets:
        targets = [l["text"] for l in labels]
    ypix = _match(items, labels, set(targets))
    values = {k: round(val(v), 4) for k, v in ypix.items()}
    res = VerifyResult(status="ok", tolerance=tol_frac * cal["min_tick"], residual=cal["resid"],
                       axis_range=cal["range"], tick_interval=cal["step"], chart_kind=kind,
                       values={t: values[t] for t in targets})
    if qtype == "read_value":
        py = ypix[targets[0]]
        grid = sorted({round(y, 2) for y in cal["tick_ys"]} |
                      {round(_fl(g, "y1"), 2) for g in idx.get(("line", "grid"), [])})
        for lo, hi in zip(grid, grid[1:]):          # pixel y grows downwards
            if lo <= py <= hi and abs(py - (lo + hi) / 2) <= GRID_PX:
                raise _Reject("value sits midway between two gridlines (equally readable as two values)")
        res.answer = round(values[targets[0]], 4)
    elif qtype == "compare":
        va, vb = values[targets[0]], values[targets[1]]
        if abs(va - vb) < cal["step"]:
            raise _Reject(f"near-tie: values differ by {abs(va - vb):.3g} < one tick interval {cal['step']:.3g}")
        res.answer = targets[0] if va > vb else targets[1]
        res.difference = round(abs(va - vb), 4)
    elif qtype == "count_above":
        lines = idx.get(("line", "threshold"), [])
        if len(lines) != 1:
            raise _Reject(f"expected exactly one dashed threshold line, found {len(lines)}")
        thr = val((_fl(lines[0], "y1") + _fl(lines[0], "y2")) / 2)
        lab = idx.get(("text", "threshold-label"), [])
        if lab and abs(_num(_text(lab[0])) - thr) > RESIDUAL_FRAC * cal["range"] * 2:
            raise _Reject("threshold label text disagrees with the drawn line position")
        q_thr = question.get("threshold")
        if q_thr is not None and abs(q_thr - thr) > RESIDUAL_FRAC * cal["range"] * 2:
            raise _Reject("question threshold disagrees with the drawn line position")
        res.threshold_value = round(thr, 4)
        for t in targets:
            if abs(values[t] - thr) < THRESHOLD_FRAC * cal["range"]:
                raise _Reject(f"{t!r} lies within {THRESHOLD_FRAC:.0%} of the threshold")
        res.answer = int(sum(values[t] > thr for t in targets))
    else:
        raise _Reject(f"unknown question type {qtype!r}")
    return res


def verify_svg(svg_path, question: dict, tol_frac: float = 0.5) -> VerifyResult:
    try:
        return _verify(svg_path, question, tol_frac)
    except _Reject as e:
        return VerifyResult(status="rejected", reason=str(e))


def cross_check(result: VerifyResult | dict, spec_path) -> bool:
    """Compare an ACCEPTED verifier result with the generator's intended answer. Raises on mismatch."""
    r = result.to_dict() if isinstance(result, VerifyResult) else result
    if r["status"] != "ok":
        raise ValueError("cannot cross-check a rejected result")
    spec = json.loads(open(spec_path, encoding="utf-8").read())
    it = spec["intended"]
    got, want, qt = r["answer"], it["answer"], it["type"]
    if qt == "read_value":
        ok = abs(got - want) <= it["tolerance"]
    elif qt == "compare":
        ok = str(got).lower() == str(want).lower()
    else:
        ok = int(got) == int(want)
    if not ok:
        raise CrossCheckError(f"{spec['chart_id']}: verifier recovered {got!r}, generator intended {want!r}")
    return True
