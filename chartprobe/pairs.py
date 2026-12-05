"""Paired-trial construction, the one-factor guard and dataset building.

A trial = one seed (one base dataset) + one chart type + one question. Its charts are the
baseline plus every (factor, level>0). Pairs are adjacent levels along each ladder and
baseline-vs-hardest. If ANY chart of a trial is rejected by the verifier, the whole trial is
resampled with a new sub-seed (so A and B always share data and the dataset size is constant).
"""
from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

from .config import CHART_TYPES, QTYPES
from .factors import FACTORS
from .generator import base_dataset, generate, make_chart_id
from .questions import make_question
from .verifier import cross_check, verify_svg

MAX_ATTEMPTS = 80
INTERACTIONS = [(("font_size", 2), ("bar_gap", 2))]   # only used with --interaction


class PairGuardError(ValueError):
    pass


def guard_one_factor(spec_a, spec_b, allowed: int = 1) -> None:
    """Raise unless the two spec files differ in exactly ``allowed`` factor(s) and share all data."""
    a = json.loads(Path(spec_a).read_text())
    b = json.loads(Path(spec_b).read_text())
    if a.get("baseline_labels", "all") != b.get("baseline_labels", "all"):
        raise PairGuardError(f"pair mixes baseline label settings: {a['chart_id']} vs {b['chart_id']}")
    for key in ("seed", "chart_type", "categories", "values", "distractor", "decimals",
                "question"):
        if a[key] != b[key]:
            raise PairGuardError(f"pair differs in {key!r}: {a['chart_id']} vs {b['chart_id']}")
    # the intended ANSWER must match; its tolerance legitimately follows the axis tick step
    if (a["intended"]["type"], a["intended"]["answer"]) != (b["intended"]["type"], b["intended"]["answer"]):
        raise PairGuardError(f"intended answers differ: {a['chart_id']} vs {b['chart_id']}")
    fa, fb = a["factors"], b["factors"]
    diff = [k for k in set(fa) | set(fb) if fa.get(k, 0) != fb.get(k, 0)]
    if len(diff) != allowed:
        raise PairGuardError(f"expected {allowed} differing factor(s), got {sorted(diff)}: "
                             f"{a['chart_id']} vs {b['chart_id']}")
    if a["shown_n"] != b["shown_n"] and "label_clutter" not in diff:
        raise PairGuardError("category count differs without label_clutter changing")


def conditions(interaction: bool = False, chart_type: str = "bar",
               baseline_labels: str = "all") -> list[tuple[str, int, dict]]:
    """[(factor_name, level, factors_dict)], baseline first. Factors that cannot change the
    image for this chart type (bar_gap on a line chart) are skipped: identical images would
    make a meaningless pair."""
    out = [("baseline", 0, {})]
    for name, f in FACTORS.items():
        if chart_type not in f.chart_types:
            continue
        if baseline_labels == "none" and name == "data_labels":
            continue                     # no labels anywhere: this factor cannot vary in this arm
        for lvl in range(1, f.n_levels):
            out.append((name, lvl, {name: lvl}))
    if interaction and chart_type == "bar":
        for (f1, l1), (f2, l2) in INTERACTIONS:
            out.append((f"{f1}+{f2}", max(l1, l2), {f1: l1, f2: l2}))
    return out


def trial_kind(t: int) -> tuple[str, str]:
    return CHART_TYPES[t % 2], QTYPES[(t // 2) % 3]


def build_dataset(n_trials: int, seed: int, out_dir, interaction: bool = False,
                  with_diff: bool = False, log=print, baseline_labels: str = "all") -> dict:
    out = Path(out_dir)
    charts = out / "charts"
    if out.exists():
        for p in ("charts", "png"):
            shutil.rmtree(out / p, ignore_errors=True)
    charts.mkdir(parents=True, exist_ok=True)
    items, pairs, rejected = [], [], []
    attempts, rejects = Counter(), Counter()
    skipped = []
    for t in range(n_trials):
        chart_type, qtype = trial_kind(t)
        done = False
        for attempt in range(MAX_ATTEMPTS):
            sub = seed * 1_000_003 + t * 1009 + attempt
            ds = base_dataset(sub)
            q = make_question(sub, qtype, ds, with_diff=with_diff)
            trial_items, bad, written, seen = [], False, [], {}
            for factor, lvl, fd in conditions(interaction, chart_type, baseline_labels):
                key = f"{factor}:{lvl}"
                attempts[key] += 1
                svg, spec = generate(sub, chart_type, fd, q, charts, baseline_labels=baseline_labels)
                written += [svg, spec]
                res = verify_svg(svg, q.verifier_view())
                body = svg.read_text()
                if body in seen and res.status == "ok":      # a "factor change" that changed nothing
                    res.status, res.reason = "rejected", f"image identical to condition {seen[body]}"
                seen.setdefault(body, key)
                if res.status != "ok":
                    rejects[key] += 1
                    bad = True
                    rejected.append({"trial": t, "attempt": attempt, "sub_seed": sub,
                                     "chart_id": svg.stem, "factor": factor, "level": lvl,
                                     "qtype": qtype, "reason": res.reason})
                    continue
                cross_check(res, spec)        # raises CrossCheckError on any disagreement
                trial_items.append({
                    "item_id": svg.stem, "chart_id": svg.stem, "trial": t, "sub_seed": sub,
                    "chart_type": chart_type, "qtype": qtype, "arm": baseline_labels, "factor": factor, "level": lvl,
                    "factors": fd, "question": q.model_dump(), "svg": f"charts/{svg.name}",
                    "spec": f"charts/{spec.name}", "verifier": res.to_dict(),
                    "tolerance": res.tolerance})
            if bad:
                for p in written:
                    p.unlink(missing_ok=True)
                continue
            by = {(i["factor"], i["level"]): i for i in trial_items}
            for name, f in FACTORS.items():
                if chart_type not in f.chart_types:
                    continue
                if baseline_labels == "none" and name == "data_labels":
                    continue
                spans = [(l, l + 1, "adjacent") for l in range(f.n_levels - 1)]
                if f.n_levels > 2:
                    spans.append((0, f.n_levels - 1, "baseline_vs_hardest"))
                for la, lb, kind in spans:
                    ia = by[("baseline", 0)] if la == 0 else by[(name, la)]
                    ib = by[(name, lb)]
                    guard_one_factor(out / ia["spec"], out / ib["spec"])
                    pairs.append({"pair_id": f"t{t:03d}-{name}-{la}v{lb}", "trial": t,
                                  "factor": name, "level_a": la, "level_b": lb, "kind": kind,
                                  "chart_a_id": ia["chart_id"], "chart_b_id": ib["chart_id"],
                                  "question_id": q.question_id, "qtype": qtype})
            if interaction and chart_type == "bar":
                for (f1, l1), (f2, l2) in INTERACTIONS:
                    ib = by[(f"{f1}+{f2}", max(l1, l2))]
                    guard_one_factor(out / by[("baseline", 0)]["spec"], out / ib["spec"], allowed=2)
                    pairs.append({"pair_id": f"t{t:03d}-{f1}+{f2}-0v{max(l1, l2)}", "trial": t,
                                  "factor": f"{f1}+{f2}", "level_a": 0, "level_b": max(l1, l2),
                                  "kind": "interaction", "chart_a_id": by[("baseline", 0)]["chart_id"],
                                  "chart_b_id": ib["chart_id"], "question_id": q.question_id,
                                  "qtype": qtype})
            items += trial_items
            done = True
            break
        if not done:
            skipped.append(t)
            log(f"warning: trial {t} could not be built in {MAX_ATTEMPTS} attempts")
    _jl(out / "items.jsonl", items)
    _jl(out / "pairs.jsonl", pairs)
    _jl(out / "rejected.jsonl", rejected)
    health = {"attempts": dict(attempts), "rejects": dict(rejects), "n_trials": n_trials,
              "skipped_trials": skipped, "cross_check_mismatches": 0, "seed": seed,
              "baseline_labels": baseline_labels}
    (out / "health.json").write_text(json.dumps(health, indent=1))
    log(f"generated {len(items)} charts, {len(pairs)} pairs, {len(rejected)} rejections")
    return health


def _jl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))


def read_jl(path) -> list[dict]:
    p = Path(path)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
