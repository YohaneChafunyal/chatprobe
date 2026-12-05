"""Command line: generate | verify | evaluate | report | demo | selfcheck."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path


def cmd_generate(a):
    from .pairs import build_dataset
    build_dataset(a.n_trials, a.seed, a.out, interaction=a.interaction, with_diff=a.with_diff,
                  baseline_labels=a.baseline_labels)
    _write_environment(Path(a.out))


def _write_environment(out: Path) -> None:
    """Record the software versions a dataset was built with (PNG rendering depends on cairo)."""
    import platform
    env = {"python": platform.python_version(), "platform": platform.platform()}
    from importlib import metadata
    for mod in ("numpy", "pandas", "scipy", "pydantic", "cairosvg", "cairocffi", "matplotlib", "tenacity"):
        try:
            env[mod] = metadata.version(mod)
        except Exception:
            env[mod] = "unknown"
    try:
        import cairocffi
        env["cairo_library"] = cairocffi.cairo_version_string()
    except Exception:
        env["cairo_library"] = "unknown"
    (out / "environment.json").write_text(json.dumps(env, indent=1))


def cmd_verify(a):
    from .pairs import read_jl
    from .verifier import CrossCheckError, cross_check, verify_svg
    d = Path(a.data)
    items = read_jl(d / "items.jsonl")
    bad = []
    for it in items:
        qv = {"type": it["question"]["qtype"], "targets": it["question"]["targets"],
              "threshold": it["question"]["threshold"]}
        r = verify_svg(d / it["svg"], qv)
        try:
            if r.status != "ok":
                raise CrossCheckError(f"{it['chart_id']}: now rejected: {r.reason}")
            cross_check(r, d / it["spec"])
            if r.answer != it["verifier"]["answer"]:
                raise CrossCheckError(f"{it['chart_id']}: answer changed since generation")
        except CrossCheckError as e:
            bad.append(str(e))
    n = len(items)
    rate = (n - len(bad)) / n if n else 0.0
    out = {"checked": n, "mismatches": len(bad), "agreement": rate, "detail": bad[:10]}
    (d / "verification.json").write_text(json.dumps(out, indent=1))
    h = json.loads((d / "health.json").read_text())
    h["cross_check_mismatches"] = len(bad)
    (d / "health.json").write_text(json.dumps(h, indent=1))
    print(f"verifier agreement on {n} accepted charts: {rate:.2%} ({len(bad)} mismatches)")
    if bad:
        raise CrossCheckError("; ".join(bad[:3]))


def cmd_evaluate(a):
    from .evaluator import evaluate, make_adapter
    evaluate(a.data, [make_adapter(m) for m in a.models], concurrency=a.concurrency, rpm=a.rpm,
             max_calls=a.max_calls, subset=a.subset, factors=a.factors)


def cmd_report(a):
    from .report import build_report
    build_report(a.data, a.out)


def cmd_selfcheck(a):
    from .selfcheck import run_selfcheck
    r = run_selfcheck(a.n, tempfile.mkdtemp(), raise_on_mismatch=False)
    print(json.dumps(r, indent=1))
    if r["mismatches"]:
        sys.exit(1)


def cmd_rebuild_check(a):
    from .audit import rebuild_check
    r = rebuild_check(a.n_trials, a.seed)
    if not r["identical"]:
        print("differing files:", r["differing"])
        sys.exit(1)


def cmd_audit(a):
    from .audit import make_audit
    make_audit(a.data, a.n, a.seed)


def cmd_audit_score(a):
    from .audit import score_audit
    r = score_audit(a.data, a.csv)
    ag = "n/a" if r["agreement"] is None else f"{r['agreement']:.1%}"
    print(f"manual audit: {r['agree']}/{r['answered']} agree with the verifier ({ag}); "
          f"{r['flagged_ambiguous']} flagged ambiguous; sampled {r['sampled']}")
    for dsg in r["disagreements"]:
        print("  disagreement:", dsg)


def cmd_mutation(a):
    from .mutation import run_mutation, to_markdown
    r = run_mutation(a.n)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "mutation_report.json").write_text(json.dumps(r, indent=1))
    (out / "mutation_report.md").write_text(to_markdown(r))
    print(to_markdown(r))
    if r["survivors"]:
        sys.exit(1)


def cmd_demo(a):
    import time
    from .evaluator import MockAdapter, evaluate
    from .pairs import build_dataset
    from .report import build_report
    t0 = time.time()
    out = Path(a.out)
    build_dataset(a.n_trials, 123, out)
    cmd_verify(argparse.Namespace(data=str(out)))
    evaluate(out, [MockAdapter("strong"), MockAdapter("mid"), MockAdapter("weak")], concurrency=8)
    build_report(out, out / "report")
    print(f"demo finished in {time.time() - t0:.0f}s -> {out / 'report' / 'index.html'}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="chartprobe")
    sp = p.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("generate"); g.add_argument("--n-trials", type=int, default=50)
    g.add_argument("--seed", type=int, default=123); g.add_argument("--out", default="data/")
    g.add_argument("--interaction", action="store_true", help="also build the optional two-factor interaction pair")
    g.add_argument("--with-diff", action="store_true", help="compare questions also ask 'by how much'")
    g.add_argument("--baseline-labels", choices=["all", "none"], default="all",
                   help="'none' = no printed values on any chart (the model must estimate from the axis)")
    g.set_defaults(fn=cmd_generate)
    v = sp.add_parser("verify"); v.add_argument("--data", default="data/"); v.set_defaults(fn=cmd_verify)
    e = sp.add_parser("evaluate"); e.add_argument("--data", default="data/")
    e.add_argument("--models", nargs="+", required=True, help="provider:model, e.g. anthropic:claude-sonnet-4-5")
    e.add_argument("--concurrency", type=int, default=8)
    e.add_argument("--rpm", type=float, default=None,
                   help="max requests per minute per model (free tiers are often ~5-15)")
    e.add_argument("--max-calls", type=int, default=None,
                   help="stop after this many NEW API calls (daily budget); progress is cached, re-run to continue")
    e.add_argument("--subset", choices=["all", "hardest"], default="all",
                   help="'hardest' = baseline + hardest level per factor only (saves API calls)")
    e.add_argument("--factors", nargs="+", default=None, help="restrict to these factors (baseline always kept)")
    e.set_defaults(fn=cmd_evaluate)
    r = sp.add_parser("report"); r.add_argument("--data", default="data/"); r.add_argument("--out", default="report/")
    r.set_defaults(fn=cmd_report)
    s = sp.add_parser("selfcheck", help="verifier-vs-generator agreement on N random charts")
    s.add_argument("--n", type=int, default=200); s.set_defaults(fn=cmd_selfcheck)
    rc = sp.add_parser("rebuild-check", help="build the dataset twice, prove files are byte-identical")
    rc.add_argument("--n-trials", type=int, default=12); rc.add_argument("--seed", type=int, default=123)
    rc.set_defaults(fn=cmd_rebuild_check)
    au = sp.add_parser("audit", help="make a blind manual-audit sheet (images + questions, no answers)")
    au.add_argument("--data", default="data/"); au.add_argument("--n", type=int, default=30)
    au.add_argument("--seed", type=int, default=0); au.set_defaults(fn=cmd_audit)
    asc = sp.add_parser("audit-score", help="score your answers.csv against the verifier")
    asc.add_argument("--data", default="data/"); asc.add_argument("--csv", default=None)
    asc.set_defaults(fn=cmd_audit_score)
    mu = sp.add_parser("mutation", help="mutation-test the verifier (deliberately broken charts must be caught)")
    mu.add_argument("--n", type=int, default=60); mu.add_argument("--out", default="validation/")
    mu.set_defaults(fn=cmd_mutation)
    d = sp.add_parser("demo", help="offline end-to-end run with mock models")
    d.add_argument("--out", default="demo_run"); d.add_argument("--n-trials", type=int, default=24)
    d.set_defaults(fn=cmd_demo)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
