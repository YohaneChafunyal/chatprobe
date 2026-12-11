"""report/index.html + PNG figures."""
from __future__ import annotations

import html
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import analysis as A
from .factors import FACTORS
from .render import svg_to_png

E = html.escape
COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]


def fig_curves(acc, out: Path) -> str:
    names = list(FACTORS)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharey=True)
    for ax, f in zip(axes.ravel(), names):
        for ci, (model, g) in enumerate(acc[acc.factor == f].groupby("model")):
            g = g.sort_values("level")
            x = g.level.to_numpy()
            ax.errorbar(x + (ci - 0.5) * 0.04, g.acc, yerr=[np.clip(g.acc - g.lo, 0, None), np.clip(g.hi - g.acc, 0, None)],
                        marker="o", capsize=3, label=model, color=COLORS[ci % 4])
        ax.set_title(f)
        ax.set_xticks(range(FACTORS[f].n_levels))
        ax.set_xticklabels(FACTORS[f].labels, rotation=25, fontsize=8)
        ax.set_ylim(-0.02, 1.05)
        ax.grid(alpha=.3)
    axes[0, 0].set_ylabel("accuracy (95% Wilson CI)")
    axes[1, 0].set_ylabel("accuracy (95% Wilson CI)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Accuracy vs difficulty level (x: easy \u2192 hard)")
    fig.tight_layout()
    fig.savefig(out / "fig_curves.png", dpi=110)
    plt.close(fig)
    return "fig_curves.png"


def fig_heatmaps(mats, out: Path) -> str:
    fig, axes = plt.subplots(len(mats), 1, figsize=(16, 2.6 * len(mats) + 1), squeeze=False)
    for ax, (model, m) in zip(axes[:, 0], mats.items()):
        im = ax.imshow(m.to_numpy(float), vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
        ax.set_yticks(range(len(m.index)))
        ax.set_yticklabels(["read", "compare", "count"])
        ax.set_xticks(range(len(m.columns)))
        ax.set_xticklabels(m.columns, rotation=70, ha="right", fontsize=7)
        ax.set_title(model, fontsize=10)
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m.iat[i, j]
                if v == v:
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=axes[:, 0].tolist(), shrink=.6, label="accuracy")
    fig.savefig(out / "fig_heatmap.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return "fig_heatmap.png"


def _table(head, rows, cls=""):
    h = "".join(f"<th>{E(str(c))}</th>" for c in head)
    b = "".join("<tr" + (" class='hl'" if hl else "") + ">" + "".join(f"<td>{c}</td>" for c in r) + "</tr>"
                for r, hl in rows)
    return f"<table class='{cls}'><tr>{h}</tr>{b}</table>"


def _pct(x):
    return "n/a" if x is None or x != x else f"{100 * x:.0f}%"


def build_report(data_dir, out_dir, log=print) -> Path:
    d, out = Path(data_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    D = A.load(d)
    res = D["results"]
    if res.empty:
        raise SystemExit("no results yet: run `chartprobe evaluate` first (a quota-limited run may have produced none)")
    acc = A.accuracy_table(res)
    bp = A.breaking_points(acc)
    pt = A.paired_table(res, D["pairs"])
    summ = A.summaries(pt)
    mats = A.qtype_matrix(res)
    f1, f2 = fig_curves(acc, out), fig_heatmaps(mats, out)
    results = {(r.model, r.chart_id): r for r in res.itertuples()}
    items = {i["chart_id"]: i for i in D["items"]}

    s = ["<!doctype html><html><head><meta charset='utf-8'><title>ChartProbe report</title><style>"
         "body{font-family:system-ui,sans-serif;max-width:1150px;margin:2em auto;padding:0 1em;color:#222}"
         "table{border-collapse:collapse;margin:1em 0;font-size:13px}td,th{border:1px solid #ccc;padding:3px 8px;text-align:right}"
         "th{background:#f0f0f0}td:first-child,th:first-child{text-align:left}tr.hl td{background:#ffe3e0}"
         ".gal{display:flex;gap:12px}.gal img{width:49%;border:1px solid #ccc}.card{border:1px solid #ddd;padding:10px;margin:14px 0;border-radius:6px}"
         ".ok{color:#1a7f37}.bad{color:#c62828}code{background:#f4f4f4;padding:1px 4px}</style></head><body>"]
    n_models = res.model.nunique()
    if all(m.startswith("mock:") for m in res.model.unique()):
        s.append("<div style='background:#fff3cd;border:1px solid #e0c36a;padding:10px;margin:1em 0'>"
                 "<b>DEMO REPORT.</b> Every model here is a simulated <code>mock:</code> model with "
                 "hand-set error rates. These results show the pipeline working; they say nothing about "
                 "real models.</div>")
    s.append(f"<h1>ChartProbe report</h1><p>{len(D['items'])} charts, {len(D['pairs'])} pairs, "
             f"{n_models} model(s), {len(res)} graded answers. Ground truth for scoring is the "
             f"<b>SVG verifier's</b> recovered answer, not the generator's.</p>")

    bvh = pt[pt.kind == "baseline_vs_hardest"] if len(pt) else pt
    n_max = int(bvh.n.max()) if len(bvh) else 0
    if not all(m.startswith("mock:") for m in res.model.unique()) and n_max < 12:
        s.append("<div style='background:#ffe9e0;border:1px solid #d9825b;padding:10px;margin:1em 0'>"
                 f"<b>SMALL SAMPLE / PILOT.</b> At most {n_max} complete baseline-vs-hardest pairs per comparison so far. "
                 f"With n pairs the smallest possible exact McNemar p-value is 2&times;0.5<sup>n</sup> "
                 f"(= {2 * 0.5 ** max(n_max, 1):.3g} for n={n_max}), so most differences cannot reach significance. "
                 "Read the curves and gallery as indicative only; more trials are needed for firm conclusions.</div>")
    arm = D["health"].get("baseline_labels", "all")
    s.append("<p><b>Chart regime:</b> " + ("baseline charts print the value on every bar/point (models can read a number; "
             "the data_labels factor then removes them)." if arm == "all" else
             "<b>no chart prints values</b>: models must estimate from the axis, so the other factors are tested "
             "without the printed-number shortcut (the data_labels factor is not applicable).") + "</p>")
    s.append("<h2>Why this matters</h2><p>Dashboards are where decisions get made: revenue by region, "
             "incident counts, forecast vs actual. AI assistants are increasingly asked to read them, and the "
             "failures are quiet: a model that misreads a bar by one tick, or counts the wrong number of "
             "regions above target, sounds just as confident as one that is right. The factors tested here are "
             "ordinary dashboard design choices: <b>truncated axes</b> (exaggerate differences), <b>dense gridlines "
             "and second series</b> (visual noise), <b>small fonts and crowded or rotated labels</b> (common on "
             "mobile or wallboard views), and <b>removed data labels</b> (forces estimation). A misread value feeds "
             "straight into a wrong budget call, a missed SLA breach or a wrong 'which is bigger' conclusion. "
             "Knowing <i>which</i> design choice breaks a model, and at what level, tells teams when a human must "
             "check the number and how to design charts that machines and people both read correctly.</p>")
    s.append("<h2>1. Accuracy vs difficulty</h2>"
             f"<p>Level 0 is the shared baseline chart. Error bars: 95% Wilson interval.</p><img src='{f1}' width='100%'>")

    s.append("<h2>2. Breaking points</h2><p><b>Rule:</b> for each model and factor, the breaking point is the "
             f"first level whose accuracy is more than <b>{int(A.BREAK_DROP * 100)} percentage points below that "
             "model's baseline accuracy</b>. The 95% Wilson CI of that level's accuracy is shown.</p>")
    rows = []
    for r in bp.itertuples():
        ci = "" if r.break_level is None else f"{_pct(r.acc)} [{_pct(r.lo)}, {_pct(r.hi)}]"
        rows.append(([E(r.model), E(r.factor), _pct(r.baseline_acc), E(r.break_label), ci],
                     r.break_level is not None))
    s.append(_table(["model", "factor", "baseline acc", "breaking level", "acc at level [CI]"], rows))

    s.append("<h2>3. Paired tests (headline)</h2><p>Each pair = two charts with the same data and question that "
             "differ in exactly one factor level. Outcomes: both right / both wrong / A right\u2192B wrong "
             "(<i>harm</i>) / A wrong\u2192B right. <b>Exact McNemar</b> test on the discordant counts (two-sided "
             f"binomial, p&lt;{A.ALPHA} highlighted when harm &gt; benefit). Per-test p-values are uncorrected for multiplicity.</p>")
    if pt.empty:
        s.append("<p><b>No complete pairs yet.</b> A pair needs a model answer for BOTH of its charts. Run more evaluation "
                 "(the accuracy curves above already use every answer received) and rebuild this report.</p>")
    for model, lines in summ.items():
        s.append(f"<h3>{E(model)}</h3><ul>" + "".join(f"<li>{E(l)}</li>" for l in lines) + "</ul>")
    rows = [([E(r.model), E(r.factor), f"{E(r.label_a)} \u2192 {E(r.label_b)}", E(r.kind), r.n, r.both_right,
              r.both_wrong, r.a_right_b_wrong, r.a_wrong_b_right, f"{r.p:.3g}"], bool(r.harmful))
            for r in pt.itertuples()]
    s.append(_table(["model", "factor", "A \u2192 B", "kind", "pairs", "both right", "both wrong",
                     "A right, B wrong", "A wrong, B right", "McNemar p"], rows))

    s.append(f"<h2>4. Accuracy by question type</h2><img src='{f2}' width='100%'>")

    s.append("<h2>5. Failure gallery</h2><p>Biggest flips: A answered correctly, B (one factor harder) did not.</p>")
    img = out / "img"
    img.mkdir(exist_ok=True)
    flips = A.top_flips(res, D["pairs"])
    for p in flips:
        ext = {}
        for cid in (p["chart_a_id"], p["chart_b_id"]):
            try:
                svg_to_png(d / items[cid]["svg"], img / f"{cid}.png")
                ext[cid] = "png"
            except Exception:                     # no Cairo library (common on Windows): show the SVG itself
                shutil.copy(d / items[cid]["svg"], img / f"{cid}.svg")
                ext[cid] = "svg"
        ia, ib = items[p["chart_a_id"]], items[p["chart_b_id"]]
        resp = "".join(
            f"<li><b>{E(m)}</b>: A <span class='{'ok' if results[(m, ia['chart_id'])].correct else 'bad'}'>{E(str(results[(m, ia['chart_id'])].response)[:80])}</span>"
            f" &nbsp;|&nbsp; B <span class='{'ok' if results[(m, ib['chart_id'])].correct else 'bad'}'>{E(str(results[(m, ib['chart_id'])].response)[:80])}</span></li>"
            for m in sorted(res.model.unique()))
        s.append(f"<div class='card'><b>{E(p['factor'])}</b>: {E(FACTORS[p['factor']].labels[p['level_a']])} (A) \u2192 "
                 f"{E(FACTORS[p['factor']].labels[p['level_b']])} (B) &nbsp; <small>{E(p['pair_id'])}</small>"
                 f"<div class='gal'><img src='img/{E(ia['chart_id'])}.{ext[ia['chart_id']]}'><img src='img/{E(ib['chart_id'])}.{ext[ib['chart_id']]}'></div>"
                 f"<p><b>Question:</b> {E(ia['question']['prompt'])}<br><b>Expected A:</b> {E(str(ia['verifier']['answer']))}"
                 f" (\u00b1{ia['tolerance']:.3g}) &nbsp; <b>Expected B:</b> {E(str(ib['verifier']['answer']))} (\u00b1{ib['tolerance']:.3g})</p>"
                 f"<ul>{resp}</ul></div>")
    if not flips:
        s.append("<p>No right\u2192wrong flips were observed.</p>")

    H = D["health"]
    s.append("<h2>6. Dataset health</h2>")
    keys = sorted(H["attempts"], key=lambda k: (k.split(":")[0] != "baseline", k))
    rows = [([E(k.split(":")[0]), k.split(":")[1], H["attempts"][k], H["rejects"].get(k, 0),
              _pct(H["rejects"].get(k, 0) / H["attempts"][k])], False) for k in keys]
    s.append("<p>Rejection = the verifier refused the question as ambiguous; the whole trial was resampled "
             "with a new sub-seed so pairs always share data.</p>")
    s.append(_table(["factor", "level", "charts attempted", "rejected", "rejection rate"], rows))
    vj = d / "verification.json"
    if vj.exists():
        v = __import__("json").loads(vj.read_text())
        s.append(f"<p><b>Verifier vs generator:</b> {v['checked']} accepted charts re-verified, "
                 f"agreement {v['agreement']:.2%}.</p>")
    aj = d / "audit" / "audit_result.json"
    if aj.exists():
        au = __import__("json").loads(aj.read_text())
        ag = "n/a" if au["agreement"] is None else f"{au['agreement']:.1%}"
        s.append(f"<p><b>Manual check:</b> a human read {au['answered']} randomly sampled charts blind; "
                 f"{au['agree']} agree with the verifier ({ag}); {au['flagged_ambiguous']} flagged ambiguous.</p>")
    bad = res[res.parse_error] if "parse_error" in res else res.iloc[0:0]
    if len(bad):
        s.append("<h3>Unparseable model replies (counted as wrong)</h3><p>If these are cut-off or oddly formatted replies "
                 "rather than real misreadings, fix the prompt or output limit before trusting the accuracy numbers.</p><ul>")
        for r in bad.head(5).itertuples():
            s.append(f"<li><b>{E(r.model)}</b> on <code>{E(r.chart_id)}</code>: <code>{E(str(r.response)[:300])}</code></li>")
        s.append("</ul>")
    s.append(f"<p>Skipped trials (never built): {len(H['skipped_trials'])}. "
             f"Verifier/generator cross-check mismatches: <b>{H['cross_check_mismatches']}</b> (must be 0). "
             f"Parse errors across all answers: {int(res.parse_error.sum())}.</p></body></html>")
    (out / "index.html").write_text("\n".join(s), encoding="utf-8")
    log(f"report written to {out / 'index.html'}")
    return out / "index.html"
