"""Mutation testing of the verifier.

We take valid, accepted charts and corrupt them the way a buggy generator / drawing routine
would (wrong bar height, swapped labels, mislabeled axis, missing ticks, ...). A mutant is
KILLED if the verifier rejects the corrupted chart or the cross-check against the generator's
intended answer raises. A SURVIVOR means a bug the verifier cannot see, which would be a real
weakness. Mutants are chosen to be non-equivalent (each really changes what the chart says).
"""
from __future__ import annotations

import json
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .config import CHART_TYPES, QTYPES
from .factors import FACTORS
from .generator import base_dataset, generate
from .questions import make_question
from .verifier import CrossCheckError, cross_check, verify_svg

ET.register_namespace("", "http://www.w3.org/2000/svg")


def _tag(e): return e.tag.rsplit("}", 1)[-1]
def _find(root, tag, cls): return [e for e in root.iter() if _tag(e) == tag and cls in (e.get("class") or "").split()]
def _labels(root): return sorted(_find(root, "text", "xlabel"), key=lambda e: float(e.get("x")))


def _marks(root):
    bars = sorted(_find(root, "rect", "bar"), key=lambda e: float(e.get("x")))
    if bars:
        return "bar", bars
    return "line", sorted(_find(root, "circle", "point"), key=lambda e: float(e.get("cx")))


def _get_y(kind, el): return float(el.get("y" if kind == "bar" else "cy"))


def _set_y(root, kind, marks, i, new_y):
    el = marks[i]
    if kind == "bar":
        bottom = float(el.get("y")) + float(el.get("height"))
        el.set("y", f"{new_y:.2f}")
        el.set("height", f"{bottom - new_y:.2f}")
    else:
        el.set("cy", f"{new_y:.2f}")
        pl = _find(root, "polyline", "line")
        if pl:
            pts = [p.split(",") for p in pl[0].get("points").split()]
            pts[i][1] = f"{new_y:.2f}"
            pl[0].set("points", " ".join(",".join(p) for p in pts))


def _px_per_unit(root, spec):
    ys = [float(t.get("y1")) for t in _find(root, "line", "ytick")]
    return (max(ys) - min(ys)) / (spec["axis"]["max"] - spec["axis"]["min"])


def _ctx(root, spec):
    n = spec["shown_n"]
    idx = {c: i for i, c in enumerate(spec["categories"][:n])}
    return idx, spec["values"][:n], spec["intended"]["tolerance"], _px_per_unit(root, spec)


# ------------------------------------------------------------------ mutants
def m_value_error(root, spec, q):
    idx, vals, tol, px = _ctx(root, spec)
    kind, marks = _marks(root)
    if q["type"] == "read_value":
        i = idx[q["targets"][0]]
        _set_y(root, kind, marks, i, _get_y(kind, marks[i]) - 2.5 * tol * px)   # bar drawn 2.5 tolerances too tall
    elif q["type"] == "compare":
        a, b = (idx[t] for t in q["targets"])
        ya, yb = _get_y(kind, marks[a]), _get_y(kind, marks[b])
        _set_y(root, kind, marks, a, yb)
        _set_y(root, kind, marks, b, ya)                                       # the two bar heights swapped
    else:
        thr = spec["question"]["threshold"]
        i = min((idx[t] for t in q["targets"]), key=lambda k: abs(vals[k] - thr))
        new = thr + (thr - vals[i])                                            # reflect across the threshold
        _set_y(root, kind, marks, i, _get_y(kind, marks[i]) - (new - vals[i]) * px)
    return True


def m_label_renamed(root, spec, q):
    idx, *_ = _ctx(root, spec)
    _labels(root)[idx[q["targets"][0]]].text = "ZZZZ"
    return True


def m_label_swap(root, spec, q):
    idx, vals, tol, _ = _ctx(root, spec)
    labs = _labels(root)
    if q["type"] == "compare":
        a, b = (idx[t] for t in q["targets"])
    else:
        a = idx[q["targets"][0]]
        b = max(range(len(vals)), key=lambda j: abs(vals[j] - vals[a]))
        if abs(vals[b] - vals[a]) < 2 * tol:
            return False                                                       # would be an equivalent mutant
    labs[a].text, labs[b].text = labs[b].text, labs[a].text
    return True


def m_tick_label_corrupt(root, spec, q):
    t = sorted(_find(root, "text", "ytick-label"), key=lambda e: float(e.get("y")))[0]
    t.text = f"{float(t.text) + 7:g}"
    return True


def m_axis_rescale_x2(root, spec, q):
    for t in _find(root, "text", "ytick-label"):
        t.text = f"{float(t.text) * 2:g}"
    return True


def m_ticks_removed(root, spec, q):
    drop = _find(root, "line", "ytick")[1:]
    for parent in root.iter():
        for ch in list(parent):
            if ch in drop:
                parent.remove(ch)
    return True


def m_threshold_moved(root, spec, q):
    line = _find(root, "line", "threshold")[0]
    d = 0.08 * (spec["axis"]["max"] - spec["axis"]["min"]) * _px_per_unit(root, spec)
    for k in ("y1", "y2"):
        line.set(k, f"{float(line.get(k)) - d:.2f}")
    return True


def m_duplicate_label(root, spec, q):
    idx, *_ = _ctx(root, spec)
    labs = _labels(root)
    i = idx[q["targets"][0]]
    j = i + 1 if i + 1 < len(labs) else i - 1
    labs[j].text = labs[i].text
    return True


def m_bar_removed(root, spec, q):
    idx, *_ = _ctx(root, spec)
    _, marks = _marks(root)
    victim = marks[idx[q["targets"][0]]]
    for parent in root.iter():
        if victim in list(parent):
            parent.remove(victim)
    return True


def m_labels_misaligned(root, spec, q):
    labs = _labels(root)
    if len(labs) < 2:
        return False
    slot = float(labs[1].get("x")) - float(labs[0].get("x"))
    for l in labs:
        nx = float(l.get("x")) + slot
        l.set("x", f"{nx:.2f}")
        t = l.get("transform")
        if t:
            l.set("transform", re.sub(r"rotate\(([-\d.]+) [-\d.]+ ([-\d.]+)\)",
                                      lambda m: f"rotate({m.group(1)} {nx:.2f} {m.group(2)})", t))
    return True


ALL = ("read_value", "compare", "count_above")
MUTANTS = {
    "value_error":         (m_value_error, ALL, "bar/point drawn at a wrong height (or compared pair swapped)"),
    "label_renamed":       (m_label_renamed, ALL, "target category label text corrupted"),
    "label_swap":          (m_label_swap, ("read_value", "compare"), "two category labels swapped"),
    "tick_label_corrupt":  (m_tick_label_corrupt, ALL, "one y-axis tick label mis-printed"),
    "axis_rescale_x2":     (m_axis_rescale_x2, ("read_value", "count_above"), "all y-axis labels doubled"),
    "ticks_removed":       (m_ticks_removed, ALL, "y-axis ticks missing"),
    "threshold_moved":     (m_threshold_moved, ("count_above",), "dashed line drawn at the wrong height"),
    "duplicate_label":     (m_duplicate_label, ALL, "two categories share the same label"),
    "bar_removed":         (m_bar_removed, ALL, "a data mark missing"),
    "labels_misaligned":   (m_labels_misaligned, ALL, "all category labels shifted by one slot"),
}


def run_mutation(n: int = 60, workdir=None, seed0: int = 70_000) -> dict:
    tmp = Path(workdir or tempfile.mkdtemp())
    rng = np.random.Generator(np.random.PCG64(seed0))
    stats = {k: {"applied": 0, "killed_by_rejection": 0, "killed_by_cross_check": 0, "survived": 0}
             for k in MUTANTS}
    survivors, controls, control_fail = [], 0, 0
    for i in range(n):
        seed = seed0 + i
        ct, qt = CHART_TYPES[i % 2], QTYPES[(i // 2) % 3]
        fd = {name: int(rng.integers(0, f.n_levels)) for name, f in FACTORS.items() if rng.random() < 0.3}
        q = make_question(seed, qt, base_dataset(seed))
        svg, spec_path = generate(seed, ct, fd, q, tmp / "charts")
        qv = q.verifier_view()
        base = verify_svg(svg, qv)
        if base.status != "ok":
            continue                                                           # only valid charts are mutated
        controls += 1
        try:
            cross_check(base, spec_path)
        except CrossCheckError:
            control_fail += 1
            continue
        spec = json.loads(spec_path.read_text())
        for name, (fn, qtypes, _) in MUTANTS.items():
            if qt not in qtypes:
                continue
            tree = ET.parse(svg)
            if not fn(tree.getroot(), spec, qv):
                continue
            mp = tmp / "mutants" / f"{svg.stem}__{name}.svg"
            mp.parent.mkdir(parents=True, exist_ok=True)
            tree.write(mp, encoding="utf-8")
            stats[name]["applied"] += 1
            r = verify_svg(mp, qv)
            if r.status != "ok":
                stats[name]["killed_by_rejection"] += 1
                continue
            try:
                cross_check(r, spec_path)
            except CrossCheckError:
                stats[name]["killed_by_cross_check"] += 1
                continue
            stats[name]["survived"] += 1
            survivors.append({"chart": svg.stem, "mutant": name, "answer": r.answer})
    for name, s in stats.items():
        s["killed"] = s["killed_by_rejection"] + s["killed_by_cross_check"]
        s["score"] = s["killed"] / s["applied"] if s["applied"] else None
        s["description"] = MUTANTS[name][2]
        s["applies_to"] = list(MUTANTS[name][1])
    applied = sum(s["applied"] for s in stats.values())
    killed = sum(s["killed"] for s in stats.values())
    return {"charts_requested": n, "valid_charts_mutated": controls, "control_failures": control_fail,
            "mutants_applied": applied, "mutants_killed": killed,
            "mutation_score": killed / applied if applied else None,
            "per_mutant": stats, "survivors": survivors[:20]}


def to_markdown(r: dict) -> str:
    out = ["# Verifier mutation testing", "",
           f"{r['valid_charts_mutated']} valid charts mutated; **{r['mutants_killed']} of {r['mutants_applied']} "
           f"mutants killed (score {r['mutation_score']:.1%})**. A mutant is killed when the verifier rejects the "
           "corrupted chart or the cross-check raises. Control charts that failed before mutation: "
           f"{r['control_failures']}.", "",
           "| mutant | what is broken | applied | killed by rejection | killed by cross-check | survived |",
           "|---|---|---|---|---|---|"]
    for k, s in r["per_mutant"].items():
        out.append(f"| `{k}` | {s['description']} | {s['applied']} | {s['killed_by_rejection']} | "
                   f"{s['killed_by_cross_check']} | {s['survived']} |")
    if r["survivors"]:
        out += ["", "## Survivors (verifier blind spots)", ""] + [f"- {s}" for s in r["survivors"]]
    return "\n".join(out) + "\n"
