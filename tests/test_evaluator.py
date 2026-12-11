import json

from chartprobe.evaluator import MockAdapter, evaluate, parse_answer, score
from chartprobe.pairs import build_dataset, read_jl


def test_parse_and_score():
    assert parse_answer('```json\n{"answer": 5}\n```')[:2] == (True, 5)
    assert parse_answer("no json")[0] is False
    item = {"question": {"answer_format": "number"}, "verifier": {"answer": 50}, "tolerance": 5}
    assert score(item, 54) and not score(item, 56) and score(item, "52.5") and not score(item, True)
    item = {"question": {"answer_format": "label"}, "verifier": {"answer": "Lima"}, "tolerance": 5}
    assert score(item, " lima ") and not score(item, "Oslo")
    item = {"question": {"answer_format": "integer"}, "verifier": {"answer": 3}, "tolerance": 5}
    assert score(item, 3) and score(item, 3.0) and not score(item, 3.5) and not score(item, 2)


def test_mock_end_to_end_and_cache(tmp_path):
    build_dataset(6, 3, tmp_path, log=lambda *_: None)
    rows = evaluate(tmp_path, [MockAdapter("strong"), MockAdapter("weak")], log=lambda *_: None)
    n_items = len(read_jl(tmp_path / "items.jsonl"))
    assert len(rows) == 2 * n_items
    assert {r["model"] for r in rows} == {"mock:strong", "mock:weak"}
    assert all("expected" in r and "correct" in r for r in rows)
    rows2 = evaluate(tmp_path, [MockAdapter("strong"), MockAdapter("weak")], log=lambda *_: None)
    # parseable answers come from the cache; unparseable replies are deliberately re-asked, never cached
    assert all(r["cached"] for r in rows2 if not r["parse_error"])
    first = {(r["model"], r["chart_id"]): r["correct"] for r in rows if not r["parse_error"]}
    again = {(r["model"], r["chart_id"]): r["correct"] for r in rows2 if (r["model"], r["chart_id"]) in first}
    assert first == again


def test_no_identical_images_in_dataset(tmp_path):
    import hashlib
    from chartprobe.render import svg_to_png
    build_dataset(4, 5, tmp_path, log=lambda *_: None)
    shas = [hashlib.sha256(svg_to_png(tmp_path / i["svg"])).hexdigest() for i in read_jl(tmp_path / "items.jsonl")]
    assert len(shas) == len(set(shas))


def test_png_rendering_is_deterministic(tmp_path):
    from chartprobe.render import svg_to_png
    from chartprobe.generator import generate
    svg, _ = generate(2, "line", {"font_size": 4}, None, tmp_path)
    assert svg_to_png(svg) == svg_to_png(svg)


def test_demo_cli_end_to_end_report(tmp_path):
    from chartprobe.cli import main
    main(["demo", "--out", str(tmp_path / "d"), "--n-trials", "6"])
    html = (tmp_path / "d" / "report" / "index.html").read_text()
    for section in ("Accuracy vs difficulty", "Breaking points", "Paired tests", "question type",
                    "Failure gallery", "Dataset health", "McNemar"):
        assert section in html
    assert (tmp_path / "d" / "report" / "fig_curves.png").exists()
    assert (tmp_path / "d" / "rejected.jsonl").exists()
    assert json.loads((tmp_path / "d" / "health.json").read_text())["cross_check_mismatches"] == 0


def test_wilson_contains_estimate():
    from chartprobe.analysis import wilson
    for n in (1, 5, 24, 60):
        for k in range(n + 1):
            lo, hi = wilson(k, n)
            assert 0 <= lo <= k / n <= hi <= 1


def test_rebuild_check_identical():
    from chartprobe.audit import rebuild_check
    r = rebuild_check(4, 77, log=lambda *_: None)
    assert r["identical"] and r["files"] > 10


def test_audit_roundtrip(tmp_path):
    import csv
    from chartprobe.audit import make_audit, score_audit
    build_dataset(6, 9, tmp_path, log=lambda *_: None)
    out = make_audit(tmp_path, n=12, seed=1, log=lambda *_: None)
    assert (out / "audit.html").exists()
    html = (out / "audit.html").read_text()
    items = {i["chart_id"]: i for i in read_jl(tmp_path / "items.jsonl")}
    rows = list(csv.DictReader(open(out / "answers.csv")))
    assert len(rows) == 12
    assert "verifier" not in html.lower() and "expected" not in html.lower()      # sheet is blind
    for i, r in enumerate(rows):                       # simulate an honest human: right answer, one wrong, one ambiguous
        a = items[r["item_id"]]["verifier"]["answer"]
        r["my_answer"] = "999" if i == 0 and isinstance(a, (int, float)) else str(a)
        r["ambiguous"] = "y" if i == 1 else ""
    with open(out / "answers.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["item_id", "my_answer", "ambiguous", "notes"], extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    res = score_audit(tmp_path)
    assert res["flagged_ambiguous"] == 1 and res["answered"] == 11 and res["agree"] >= 9


def test_report_labels_mock_and_unambiguous_no_break(tmp_path):
    from chartprobe.cli import main
    main(["demo", "--out", str(tmp_path / "d"), "--n-trials", "4"])
    html = (tmp_path / "d" / "report" / "index.html").read_text()
    assert "DEMO REPORT" in html
    assert "<td>none</td><td></td>" not in html      # a 'none' break label must not stand for 'no break'


def test_permanent_api_errors_are_not_retried():
    import pytest
    from chartprobe.evaluator import ModelAdapter, _call

    class E(Exception):
        def __init__(self, code):
            self.code = code

    class Bad(ModelAdapter):
        name = "bad"
        def __init__(self, code): self.n, self.code = 0, code
        def ask(self, png, prompt):
            self.n += 1
            raise E(self.code)

    a = Bad(404)
    with pytest.raises(E):
        _call(a, b"", "q")
    assert a.n == 1                      # wrong model name: fail immediately


def test_rate_limiter_spaces_requests():
    import time
    from chartprobe.evaluator import RateLimiter
    lim = RateLimiter(600)                      # one request per 0.1 s
    t0 = time.monotonic()
    for _ in range(5):
        lim.wait()
    assert time.monotonic() - t0 >= 0.38


def test_429_waits_for_server_hint_and_is_retried():
    from types import SimpleNamespace
    from chartprobe.evaluator import _transient, _wait_strategy
    class E(Exception):
        code = 429
    e = E("429 RESOURCE_EXHAUSTED ... Please retry in 18.33s.")
    assert _transient(e)                        # rate limits ARE retried
    st = SimpleNamespace(outcome=SimpleNamespace(exception=lambda: e), attempt_number=1)
    assert 19 <= _wait_strategy(st) <= 22


def test_daily_quota_detection_and_no_retry():
    import pytest
    from chartprobe.evaluator import _call, _is_daily_quota, _transient, ModelAdapter

    class E(Exception):
        code = 429
    daily = E("429 ... Generate content requests per day limit exceeded ... Please retry in 21h48.5s.")
    minute = E("429 ... requests per minute limit exceeded ... Please retry in 18.3s.")
    assert _is_daily_quota(daily) and not _is_daily_quota(minute)
    assert not _transient(daily) and _transient(minute)

    class Quota(ModelAdapter):
        name = "q"; n = 0
        def ask(self, png, prompt):
            Quota.n += 1
            raise daily
    with pytest.raises(E):
        _call(Quota(), b"", "x")
    assert Quota.n == 1                          # not retried


def test_max_calls_budget_and_resume(tmp_path):
    build_dataset(3, 5, tmp_path, log=lambda *_: None)
    n = len(read_jl(tmp_path / "items.jsonl"))
    r1 = evaluate(tmp_path, [MockAdapter("strong")], log=lambda *_: None, max_calls=10)
    assert len(r1) == 10
    r2 = evaluate(tmp_path, [MockAdapter("strong")], log=lambda *_: None, max_calls=10)
    assert len(r2) == 20 and sum(not r["cached"] for r in r2) == 10      # 10 resumed from cache + 10 new
    r3 = evaluate(tmp_path, [MockAdapter("strong")], log=lambda *_: None)
    assert len(r3) == n


def test_quota_stop_saves_progress(tmp_path):
    from chartprobe.evaluator import ModelAdapter

    class E(Exception):
        code = 429
    class Quota20(MockAdapter):
        """Answers 7 calls, then hits a per-day quota."""
        calls = 0
        def ask(self, png, prompt):
            Quota20.calls += 1
            if Quota20.calls > 7:
                raise E("429 requests per day limit exceeded. Please retry in 21h48m")
            return super().ask(png, prompt)
    build_dataset(3, 6, tmp_path, log=lambda *_: None)
    rows = evaluate(tmp_path, [Quota20("strong")], concurrency=1, log=lambda *_: None)
    assert len(rows) == 7                       # clean stop, no crash, progress kept
    again = evaluate(tmp_path, [MockAdapter("strong")], log=lambda *_: None, max_calls=5)
    assert sum(r["cached"] for r in again) == 7


def test_mutation_harness_kills_everything(tmp_path):
    from chartprobe.mutation import MUTANTS, run_mutation
    r = run_mutation(30, tmp_path)
    assert r["control_failures"] == 0
    assert r["mutation_score"] == 1.0, r["survivors"]
    assert all(s["applied"] >= 3 for s in r["per_mutant"].values())        # every mutant really ran


def test_mutation_harness_can_fail(tmp_path, monkeypatch):
    """Sanity: against a weakened checker (cross-check disabled) mutants must SURVIVE."""
    import chartprobe.mutation as mu
    monkeypatch.setattr(mu, "cross_check", lambda *a, **k: True)
    r = mu.run_mutation(20, tmp_path)
    assert r["mutation_score"] < 1.0 and r["survivors"]


def test_quota_classification_edge_cases():
    from chartprobe.evaluator import _is_daily_quota
    class E(Exception):
        code = 429
    assert _is_daily_quota(E("quota exceeded ... limit: 0, model: x"))          # free tier not available at all
    assert _is_daily_quota(E("429 ... Please retry in 120.0s"))                 # not a per-minute limit
    assert not _is_daily_quota(E("429 per minute ... Please retry in 45.0s"))


def test_subset_hardest_and_factor_filter(tmp_path):
    from chartprobe.factors import FACTORS
    build_dataset(4, 8, tmp_path, log=lambda *_: None)
    rows = evaluate(tmp_path, [MockAdapter("strong")], log=lambda *_: None, subset="hardest")
    assert rows and all(r["factor"] == "baseline" or r["level"] == FACTORS[r["factor"]].n_levels - 1 for r in rows)
    assert len(rows) < len(read_jl(tmp_path / "items.jsonl")) / 2
    rows = evaluate(tmp_path, [MockAdapter("strong")], log=lambda *_: None, subset="hardest",
                    factors=["font_size"])
    assert {r["factor"] for r in rows} == {"baseline", "font_size"}
    # the report must still build from a partial/subset run
    from chartprobe.report import build_report
    build_report(tmp_path, tmp_path / "rep", log=lambda *_: None)
    assert (tmp_path / "rep" / "index.html").exists()


def test_audit_works_without_cairo(tmp_path, monkeypatch):
    import chartprobe.audit as au
    def boom(*a, **k):
        raise OSError("no library called cairo-2 was found")
    monkeypatch.setattr(au, "svg_to_png", boom)
    build_dataset(3, 4, tmp_path, log=lambda *_: None)
    out = au.make_audit(tmp_path, n=5, seed=0, log=lambda *_: None)
    assert list((out / "img").glob("*.svg")) and "img/" in (out / "audit.html").read_text()


def test_report_builds_without_cairo(tmp_path, monkeypatch):
    import chartprobe.report as rp
    from chartprobe.cli import main
    d = tmp_path / "d"
    main(["demo", "--out", str(d), "--n-trials", "4"])
    def boom(*a, **k):
        raise OSError("no library called cairo-2 was found")
    monkeypatch.setattr(rp, "svg_to_png", boom)
    rp.build_report(d, tmp_path / "rep", log=lambda *_: None)
    assert (tmp_path / "rep" / "index.html").exists()


def test_service_outage_skips_and_stops_then_resumes(tmp_path, monkeypatch):
    """Google returning 503s / dropped connections must not crash the run; progress is kept."""
    import chartprobe.evaluator as ev
    monkeypatch.setattr(ev, "_WAIT_SCALE", 0)                 # retry loops run instantly in the test

    class Down(MockAdapter):
        def ask(self, png, prompt):
            raise ConnectionError("Server disconnected without sending a response.")

    build_dataset(3, 11, tmp_path, log=lambda *_: None)
    rows = evaluate(tmp_path, [Down("strong")], concurrency=1, log=lambda *_: None)
    assert rows == []                                         # nothing answered, but no crash
    rows = evaluate(tmp_path, [MockAdapter("strong")], log=lambda *_: None, max_calls=6)
    assert len(rows) == 6                                     # next run continues normally


def test_isolated_failures_are_skipped_not_fatal(tmp_path, monkeypatch):
    import chartprobe.evaluator as ev
    monkeypatch.setattr(ev, "_WAIT_SCALE", 0)

    class Flaky(MockAdapter):
        calls = 0
        def ask(self, png, prompt):
            Flaky.calls += 1
            if Flaky.calls <= 8:                              # first item fails all 8 attempts, then service recovers
                raise ConnectionError("503 UNAVAILABLE high demand")
            return super().ask(png, prompt)

    build_dataset(2, 12, tmp_path, log=lambda *_: None)
    n = len(read_jl(tmp_path / "items.jsonl"))
    rows = evaluate(tmp_path, [Flaky("strong")], concurrency=1, log=lambda *_: None)
    assert len(rows) == n - 1                                 # exactly one chart skipped, run completed
    rows = evaluate(tmp_path, [MockAdapter("strong")], log=lambda *_: None)
    assert len(rows) == n                                     # the skipped chart is picked up next run


def test_no_labels_arm(tmp_path):
    from chartprobe.generator import base_dataset, generate
    from chartprobe.questions import make_question
    from chartprobe.pairs import conditions
    q = make_question(4, "read_value", base_dataset(4))
    a, _ = generate(4, "bar", {}, q, tmp_path, baseline_labels="all")
    n, _ = generate(4, "bar", {}, q, tmp_path, baseline_labels="none")
    assert "datalabel" in a.read_text() and "datalabel" not in n.read_text()
    assert a.name != n.name and n.name.endswith("-nolabels.svg")
    assert "data_labels" not in {c[0] for c in conditions(False, "bar", "none")}
    build_dataset(3, 5, tmp_path / "d", log=lambda *_: None, baseline_labels="none")
    items = read_jl(tmp_path / "d" / "items.jsonl")
    assert items and all(i["arm"] == "none" and i["factor"] != "data_labels" for i in items)
    assert not any("datalabel" in (tmp_path / "d" / i["svg"]).read_text() for i in items)
    rows = evaluate(tmp_path / "d", [MockAdapter("strong")], log=lambda *_: None)
    from chartprobe.report import build_report
    build_report(tmp_path / "d", tmp_path / "rep", log=lambda *_: None)
    assert "no chart prints values" in (tmp_path / "rep" / "index.html").read_text()


def test_small_sample_banner_for_real_models(tmp_path):
    """A real (non-mock) model with few pairs must get a loud small-sample warning."""
    import json
    from chartprobe.report import build_report
    build_dataset(3, 21, tmp_path, log=lambda *_: None)
    rows = evaluate(tmp_path, [MockAdapter("strong")], log=lambda *_: None)
    for r in rows:
        r["model"] = "gemini:test"
    (tmp_path / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    build_report(tmp_path, tmp_path / "rep", log=lambda *_: None)
    html = (tmp_path / "rep" / "index.html").read_text()
    assert "SMALL SAMPLE" in html and "DEMO REPORT" not in html


def test_exact_mcnemar_matches_reference():
    """Compare with an independent definition of the two-sided exact binomial test (the one scipy uses):
    sum the probability of every outcome that is no more likely than the observed one. scipy itself is
    optional, so it is only used as an extra check when installed."""
    from math import comb
    from chartprobe.analysis import exact_mcnemar_p

    def reference(b, c):
        n, k = b + c, min(b, c)
        if n == 0:
            return 1.0
        pobs = comb(n, k)
        return min(1.0, sum(comb(n, i) for i in range(n + 1) if comb(n, i) <= pobs * (1 + 1e-7)) / 2 ** n)

    try:
        from scipy.stats import binomtest
    except ImportError:
        binomtest = None
    for n in range(0, 41):
        for b in range(n + 1):
            got = exact_mcnemar_p(b, n - b)
            assert abs(got - reference(b, n - b)) < 1e-9, (b, n)
            if binomtest is not None and n:
                assert abs(got - binomtest(b, n, 0.5).pvalue) < 1e-9, (b, n)
    assert abs(exact_mcnemar_p(9, 1) - 0.021484375) < 1e-12     # the demo report's p=0.0215 for 9 vs 1


def test_report_with_answers_but_no_complete_pair(tmp_path):
    """A pilot with a single answered chart has no complete pair; the report must still build."""
    from chartprobe.report import build_report
    build_dataset(2, 31, tmp_path, log=lambda *_: None)
    rows = evaluate(tmp_path, [MockAdapter("strong")], log=lambda *_: None, max_calls=1)
    assert len(rows) == 1
    build_report(tmp_path, tmp_path / "rep", log=lambda *_: None)
    html = (tmp_path / "rep" / "index.html").read_text()
    assert "No complete pairs yet" in html


def test_unparseable_replies_are_not_cached_and_are_shown(tmp_path):
    from chartprobe.report import build_report

    class Garbage(MockAdapter):
        calls = 0
        def ask(self, png, prompt):
            Garbage.calls += 1
            return "Sure! The value is about seventy."

    build_dataset(2, 41, tmp_path, log=lambda *_: None)
    rows = evaluate(tmp_path, [Garbage("strong")], concurrency=1, log=lambda *_: None, max_calls=2)
    assert len(rows) == 2 and all(r["parse_error"] and not r["correct"] for r in rows)
    assert not list((tmp_path / "cache").rglob("*.json"))              # nothing cached
    before = Garbage.calls
    evaluate(tmp_path, [Garbage("strong")], concurrency=1, log=lambda *_: None, max_calls=2)
    assert Garbage.calls > before                                      # asked again, not served from cache
    build_report(tmp_path, tmp_path / "rep", log=lambda *_: None)
    assert "Unparseable model replies" in (tmp_path / "rep" / "index.html").read_text()
