"""Accuracy curves, breaking points and paired (McNemar) statistics."""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from .factors import FACTORS, level_label
from .pairs import read_jl

BREAK_DROP = 0.15       # a "breaking point" = first level >15 percentage points below baseline
ALPHA = 0.05


def exact_mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value = two-sided binomial test of min(b,c) out of b+c at p=0.5.
    For p=0.5 the distribution is symmetric, so p = min(1, 2 * P(X <= min(b,c)))."""
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, min(p, c - h)), min(1.0, max(p, c + h))     # CI always contains the estimate


def load(data_dir) -> dict:
    d = Path(data_dir)
    res = pd.DataFrame(read_jl(d / "results.jsonl"))
    return {"results": res, "items": read_jl(d / "items.jsonl"), "pairs": read_jl(d / "pairs.jsonl"),
            "rejected": read_jl(d / "rejected.jsonl"),
            "health": __import__("json").loads((d / "health.json").read_text())}


def _cond(df: pd.DataFrame, factor: str, level: int) -> pd.DataFrame:
    if level == 0:
        return df[df.factor == "baseline"]
    return df[(df.factor == factor) & (df.level == level)]


def accuracy_table(res: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in sorted(res.model.unique()):
        m = res[res.model == model]
        for fname, f in FACTORS.items():
            for lvl in range(f.n_levels):
                sub = _cond(m, fname, lvl)
                n, k = len(sub), int(sub.correct.sum())
                lo, hi = wilson(k, n)
                rows.append({"model": model, "factor": fname, "level": lvl,
                             "label": f.labels[lvl], "n": n, "k": k,
                             "acc": k / n if n else float("nan"), "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def breaking_points(acc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, fname), g in acc.groupby(["model", "factor"]):
        g = g.sort_values("level")
        base = g.iloc[0]
        hit = None
        for _, r in g.iloc[1:].iterrows():
            if r.n and r.acc < base.acc - BREAK_DROP:
                hit = r
                break
        rows.append({"model": model, "factor": fname, "baseline_acc": base.acc,
                     "break_level": None if hit is None else int(hit.level),
                     "break_label": "no break" if hit is None else hit.label,
                     "acc": None if hit is None else hit.acc,
                     "lo": None if hit is None else hit.lo, "hi": None if hit is None else hit.hi})
    return pd.DataFrame(rows)


def paired_table(res: pd.DataFrame, pairs: list[dict]) -> pd.DataFrame:
    ok = {(r.model, r.chart_id): bool(r.correct) for r in res.itertuples()}
    agg: dict[tuple, dict] = {}
    for p in pairs:
        if p["kind"] == "interaction":
            continue
        for model in res.model.unique():
            a, b = ok.get((model, p["chart_a_id"])), ok.get((model, p["chart_b_id"]))
            if a is None or b is None:
                continue
            key = (model, p["factor"], p["level_a"], p["level_b"], p["kind"])
            c = agg.setdefault(key, {"both_right": 0, "both_wrong": 0, "a_right_b_wrong": 0,
                                     "a_wrong_b_right": 0})
            c["both_right" if a and b else "both_wrong" if not a and not b else
              "a_right_b_wrong" if a else "a_wrong_b_right"] += 1
    cols = ["model", "factor", "level_a", "level_b", "kind", "label_a", "label_b", "n", "both_right",
            "both_wrong", "a_right_b_wrong", "a_wrong_b_right", "p", "harmful"]
    rows = []
    for (model, fac, la, lb, kind), c in agg.items():
        b_, c_ = c["a_right_b_wrong"], c["a_wrong_b_right"]
        p = exact_mcnemar_p(b_, c_)                                          # exact McNemar
        n = sum(c.values())
        rows.append({"model": model, "factor": fac, "level_a": la, "level_b": lb, "kind": kind,
                     "label_a": level_label(fac, la), "label_b": level_label(fac, lb), "n": n,
                     **c, "p": p, "harmful": b_ > c_ and p < ALPHA})
    if not rows:          # no pair has answers for BOTH charts yet (small pilot): empty but well-formed table
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows).sort_values(["model", "factor", "level_a", "level_b"]).reset_index(drop=True)


def summaries(pt: pd.DataFrame) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for model, g in pt.groupby("model"):
        lines = []
        for r in g[g.harmful].itertuples():
            nm = r.factor.replace("_", " ")
            lines.append(f"{model} fails when {nm} goes from {r.label_a} to {r.label_b} "
                         f"(p={r.p:.3g}, {r.a_right_b_wrong} of {r.n} pairs flipped "
                         f"right\u2192wrong, {r.a_wrong_b_right} flipped wrong\u2192right).")
        if not lines:
            lines = [f"{model}: no single-factor change caused a statistically significant "
                     f"increase in errors (exact McNemar, p<{ALPHA})."]
        out[model] = lines
    return out


def qtype_matrix(res: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """model -> DataFrame(rows=question type, cols=condition) of accuracy."""
    out = {}
    for model, m in res.groupby("model"):
        cols = {"baseline": m[m.factor == "baseline"]}
        for fname, f in FACTORS.items():
            for lvl in range(1, f.n_levels):
                cols[f"{fname}:{f.labels[lvl]}"] = m[(m.factor == fname) & (m.level == lvl)]
        mat = pd.DataFrame({c: s.groupby("qtype").correct.mean() for c, s in cols.items()})
        out[model] = mat.reindex(["read_value", "compare", "count_above"])
    return out


def top_flips(res: pd.DataFrame, pairs: list[dict], k: int = 10) -> list[dict]:
    ok = {(r.model, r.chart_id): r for r in res.itertuples()}
    cands = []
    for p in pairs:
        if p["kind"] == "interaction":
            continue
        flipped = [m for m in res.model.unique()
                   if (m, p["chart_a_id"]) in ok and (m, p["chart_b_id"]) in ok
                   and ok[(m, p["chart_a_id"])].correct and not ok[(m, p["chart_b_id"])].correct]
        if flipped:
            cands.append((len(flipped), p["level_b"] - p["level_a"], p, flipped))
    cands.sort(key=lambda t: (-t[0], -t[1], t[2]["pair_id"]))
    seen, out = set(), []
    for n, _, p, fl in cands:
        if (p["factor"], p["level_a"], p["level_b"]) in seen and len(out) >= k // 2:
            continue
        seen.add((p["factor"], p["level_a"], p["level_b"]))
        out.append({**p, "flipped_models": fl})
        if len(out) >= k:
            break
    return out
