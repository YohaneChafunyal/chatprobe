import ast
import json
from pathlib import Path

import pytest

import chartprobe.verifier as verifier_mod
from chartprobe.factors import FACTORS, apply_factors
from chartprobe.config import RenderParams
from chartprobe.generator import base_dataset, generate
from chartprobe.pairs import PairGuardError, build_dataset, guard_one_factor
from chartprobe.questions import make_question
from chartprobe.selfcheck import run_selfcheck
from chartprobe.verifier import cross_check, verify_svg


def test_seed_reproducibility_byte_identical(tmp_path):
    for ct in ("bar", "line"):
        for fd in ({}, {"font_size": 3, "gridlines": 3}, {"label_clutter": 4}):
            q = make_question(11, "count_above", base_dataset(11))
            a = generate(11, ct, fd, q, tmp_path / "a")
            b = generate(11, ct, fd, q, tmp_path / "b")
            assert a[0].read_bytes() == b[0].read_bytes()
            assert a[1].read_bytes() == b[1].read_bytes()


def test_level_zero_is_baseline():
    for f in FACTORS.values():
        p = apply_factors({f.name: 0})
        assert p == RenderParams(), f.name


def test_pair_guard(tmp_path):
    q = make_question(5, "read_value", base_dataset(5))
    _, s0 = generate(5, "bar", {}, q, tmp_path)
    _, s1 = generate(5, "bar", {"font_size": 1}, q, tmp_path)
    _, s2 = generate(5, "bar", {"font_size": 1, "bar_gap": 2}, q, tmp_path)
    _, s3 = generate(6, "bar", {"font_size": 1}, make_question(6, "read_value", base_dataset(6)), tmp_path)
    guard_one_factor(s0, s1)                                   # ok: exactly one factor
    with pytest.raises(PairGuardError):
        guard_one_factor(s0, s2)                               # two factors differ
    with pytest.raises(PairGuardError):
        guard_one_factor(s1, s1)                               # zero factors differ
    with pytest.raises(PairGuardError):
        guard_one_factor(s0, s3)                               # data differs
    guard_one_factor(s0, s2, allowed=2)                        # explicit interaction mode


def test_verifier_agreement_200_random_charts(tmp_path):
    r = run_selfcheck(200, tmp_path)
    print("VERIFIER AGREEMENT", r)
    assert r["accepted"] >= 150
    assert r["truncated_axis_charts"] >= 40
    assert r["mismatches"] == 0
    assert r["agreement"] >= 0.99


def _svg(bars, labels, ticks=(0, 20, 40, 60, 80, 100), thr=None, tick_labels=None, grid=False):
    """Hand-built chart: y pixel = 400 - 3*value."""
    o = ['<svg xmlns="http://www.w3.org/2000/svg" width="800" height="500">']
    for k, t in enumerate(ticks):
        y = 400 - 3 * t
        o.append(f'<line class="ytick" x1="64" y1="{y}" x2="70" y2="{y}"/>')
        lab = tick_labels[k] if tick_labels else t
        o.append(f'<text class="ytick-label" x="60" y="{y + 5.6}" font-size="16" text-anchor="end">{lab}</text>')
        if grid:
            o.append(f'<line class="grid" x1="70" y1="{y}" x2="780" y2="{y}"/>')
    for i, v in enumerate(bars):
        cx = 150 + 140 * i
        o.append(f'<rect class="bar" data-series="0" x="{cx - 30}" y="{400 - 3 * v}" width="60" height="{3 * v}"/>')
        o.append(f'<text class="xlabel" x="{cx}" y="430" font-size="16" text-anchor="middle">{labels[i]}</text>')
    if thr is not None:
        o.append(f'<line class="threshold" x1="70" y1="{400 - 3 * thr}" x2="780" y2="{400 - 3 * thr}" stroke-dasharray="6,4"/>')
    o.append("</svg>")
    return "\n".join(o)


def _write(tmp_path, name, s):
    p = tmp_path / name
    p.write_text(s)
    return p


def test_verifier_accepts_clean_handbuilt(tmp_path):
    p = _write(tmp_path, "ok.svg", _svg([30, 66, 50], ["A", "B", "C"], thr=60))
    assert verify_svg(p, {"type": "read_value", "targets": ["B"]}).answer == pytest.approx(66)
    assert verify_svg(p, {"type": "compare", "targets": ["A", "B"]}).answer == "B"
    assert verify_svg(p, {"type": "count_above", "targets": [], "threshold": 60}).answer == 1


def test_verifier_rejects_near_tie(tmp_path):
    p = _write(tmp_path, "tie.svg", _svg([50, 55, 90], ["A", "B", "C"]))
    r = verify_svg(p, {"type": "compare", "targets": ["A", "B"]})
    assert r.status == "rejected" and "near-tie" in r.reason


def test_verifier_rejects_value_on_threshold(tmp_path):
    p = _write(tmp_path, "thr.svg", _svg([30, 61, 90], ["A", "B", "C"], thr=60))
    r = verify_svg(p, {"type": "count_above", "targets": ["A", "B", "C"], "threshold": 60})
    assert r.status == "rejected" and "threshold" in r.reason


def test_verifier_rejects_duplicate_labels(tmp_path):
    p = _write(tmp_path, "dup.svg", _svg([30, 70, 50], ["A", "B", "A"]))
    r = verify_svg(p, {"type": "read_value", "targets": ["A"]})
    assert r.status == "rejected" and "duplicated" in r.reason


def test_verifier_rejects_overlapping_labels(tmp_path):
    p = _write(tmp_path, "ov.svg", _svg([30, 70, 50], ["Alpha", "Alpha2", "C"]).replace("140 *", "").replace(
        'x="290"', 'x="160"'))
    r = verify_svg(p, {"type": "read_value", "targets": ["Alpha"]})
    assert r.status == "rejected"


def test_verifier_rejects_few_ticks_and_bad_calibration(tmp_path):
    p = _write(tmp_path, "t1.svg", _svg([30, 70], ["A", "B"], ticks=(0,)))
    assert verify_svg(p, {"type": "read_value", "targets": ["A"]}).reason.startswith("fewer than two ticks")
    p = _write(tmp_path, "t2.svg", _svg([30, 70], ["A", "B"], tick_labels=[0, 20, 40, 75, 80, 100]))
    assert "calibration residual" in verify_svg(p, {"type": "read_value", "targets": ["A"]}).reason


def test_verifier_rejects_value_midway_between_gridlines(tmp_path):
    p = _write(tmp_path, "g.svg", _svg([30, 70, 50], ["A", "B", "C"], grid=True))   # 70 = midway of 60/80
    r = verify_svg(p, {"type": "read_value", "targets": ["B"]})
    assert r.status == "rejected" and "gridline" in r.reason


def test_verifier_module_imports_nothing_from_package():
    tree = ast.parse(Path(verifier_mod.__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative import in verifier"
            assert not (node.module or "").startswith("chartprobe")
        if isinstance(node, ast.Import):
            for a in node.names:
                assert not a.name.startswith("chartprobe")


def test_build_dataset_pairs_share_data(tmp_path):
    h = build_dataset(3, 7, tmp_path, log=lambda *_: None)
    pairs = [json.loads(l) for l in (tmp_path / "pairs.jsonl").read_text().splitlines()]
    assert pairs and h["cross_check_mismatches"] == 0
    assert {p["factor"] for p in pairs} == set(FACTORS)
