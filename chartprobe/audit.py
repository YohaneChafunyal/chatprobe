"""Repeatability proof (rebuild-check) and the manual validity audit (audit / audit-score)."""
from __future__ import annotations

import csv
import hashlib
import html
import json
import random
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

from .evaluator import score
from .pairs import build_dataset, read_jl
from .render import svg_to_png

MANIFEST_FILES = ("items.jsonl", "pairs.jsonl", "rejected.jsonl", "health.json")


def manifest(data_dir) -> dict[str, str]:
    d = Path(data_dir)
    files = sorted((d / "charts").glob("*")) + [d / f for f in MANIFEST_FILES]
    return {str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def rebuild_check(n_trials: int = 12, seed: int = 123, log=print) -> dict:
    """Build the same dataset twice from scratch and compare a SHA-256 manifest of every file."""
    quiet = lambda *_: None
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        build_dataset(n_trials, seed, a, log=quiet)
        build_dataset(n_trials, seed, b, log=quiet)
        ma, mb = manifest(a), manifest(b)
    diff = sorted(k for k in set(ma) | set(mb) if ma.get(k) != mb.get(k))
    root = hashlib.sha256(json.dumps(ma, sort_keys=True).encode()).hexdigest()
    out = {"files": len(ma), "identical": not diff, "differing": diff[:10], "manifest_sha256": root,
           "n_trials": n_trials, "seed": seed}
    log(f"rebuild-check: {len(ma)} files, {'IDENTICAL' if not diff else f'{len(diff)} DIFFER'} "
        f"(manifest sha256 {root[:16]}...)")
    return out


def make_audit(data_dir, n: int = 30, seed: int = 0, log=print) -> Path:
    """Stratified random sample (round-robin over question type x factor). The sheet hides the
    verifier's answer so your reading is independent."""
    d = Path(data_dir)
    items = read_jl(d / "items.jsonl")
    rng = random.Random(seed)
    groups: dict[tuple, list] = defaultdict(list)
    for it in items:
        groups[(it["qtype"], it["factor"])].append(it)
    keys = sorted(groups)
    rng.shuffle(keys)
    for k in keys:
        rng.shuffle(groups[k])
    picked = []
    while len(picked) < min(n, len(items)):
        for k in keys:
            if groups[k] and len(picked) < n:
                picked.append(groups[k].pop())
    rng.shuffle(picked)
    out = d / "audit"
    (out / "img").mkdir(parents=True, exist_ok=True)
    rows = []
    fallback = False
    for i, it in enumerate(picked, 1):
        ext = "png"
        try:
            svg_to_png(d / it["svg"], out / "img" / f"{it['chart_id']}.png")
        except Exception:               # no Cairo library on this machine: show the SVG directly (same drawing)
            shutil.copy(d / it["svg"], out / "img" / f"{it['chart_id']}.svg")
            ext, fallback = "svg", True
        rows.append(f"<tr><td>{i}</td><td><img src='img/{html.escape(it['chart_id'])}.{ext}' width='520'></td>"
                    f"<td><code>{html.escape(it['chart_id'])}</code><br><br>{html.escape(it['question']['prompt'])}</td></tr>")
    (out / "audit.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>ChartProbe manual audit</title>"
        "<style>body{font-family:system-ui;max-width:1000px;margin:2em auto}td{border-bottom:1px solid #ccc;padding:8px;vertical-align:top}</style>"
        "<h1>ChartProbe manual audit</h1><p>Answer each question by eye (no tools). Write answers in "
        "<code>answers.csv</code>: <code>my_answer</code> = number / category label / integer; "
        "<code>ambiguous</code> = y if you could not give one confident answer; <code>notes</code> optional.</p>"
        f"<table>{''.join(rows)}</table>", encoding="utf-8")
    with open(out / "answers.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "my_answer", "ambiguous", "notes"])
        for it in picked:
            w.writerow([it["chart_id"], "", "", ""])
    if fallback:
        log("note: Cairo not available here, so the sheet shows the SVG files directly (same charts).")
    log(f"audit sheet: {out / 'audit.html'}  |  fill in: {out / 'answers.csv'}  |  then run: chartprobe audit-score")
    return out


def score_audit(data_dir, csv_path=None) -> dict:
    d = Path(data_dir)
    csv_path = Path(csv_path) if csv_path else d / "audit" / "answers.csv"
    items = {i["chart_id"]: i for i in read_jl(d / "items.jsonl")}
    n = answered = amb = agree = 0
    by_q: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    errs, disagree = [], []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            n += 1
            it = items[row["item_id"]]
            if (row.get("ambiguous") or "").strip().lower().startswith("y"):
                amb += 1
                continue
            ans = (row.get("my_answer") or "").strip()
            if not ans:
                continue
            answered += 1
            ok = score(it, ans)
            agree += ok
            by_q[it["qtype"]][0] += ok
            by_q[it["qtype"]][1] += 1
            if it["question"]["answer_format"] == "number":
                try:
                    errs.append(abs(float(ans) - it["verifier"]["answer"]))
                except ValueError:
                    pass
            if not ok:
                disagree.append({"chart_id": it["chart_id"], "mine": ans, "verifier": it["verifier"]["answer"]})
    res = {"sampled": n, "answered": answered, "flagged_ambiguous": amb, "agree": agree,
           "agreement": agree / answered if answered else None,
           "by_qtype": {k: {"agree": v[0], "n": v[1]} for k, v in by_q.items()},
           "mean_abs_numeric_error": sum(errs) / len(errs) if errs else None,
           "disagreements": disagree}
    (d / "audit" / "audit_result.json").write_text(json.dumps(res, indent=1))
    return res
