"""Verifier-vs-generator agreement experiment on random charts (incl. truncated axes)."""
from __future__ import annotations

import numpy as np

from .config import CHART_TYPES, QTYPES
from .factors import FACTORS
from .generator import base_dataset, generate
from .questions import make_question
from .verifier import CrossCheckError, cross_check, verify_svg


def run_selfcheck(n: int, workdir, seed0: int = 90_000, raise_on_mismatch: bool = True) -> dict:
    rng = np.random.Generator(np.random.PCG64(seed0))
    acc = rej = trunc = 0
    mism: list[str] = []
    max_err = 0.0
    reasons: dict[str, int] = {}
    for i in range(n):
        seed = seed0 + i
        ct, qt = CHART_TYPES[i % 2], QTYPES[(i // 2) % 3]
        fd = {}
        for name, f in FACTORS.items():
            if rng.random() < 0.4:
                fd[name] = int(rng.integers(0, f.n_levels))
        if i % 4 == 0:
            fd["axis_truncation"] = int(rng.integers(1, 4))      # guarantee truncated axes
        trunc += fd.get("axis_truncation", 0) > 0
        q = make_question(seed, qt, base_dataset(seed))
        svg, spec = generate(seed, ct, fd, q, workdir)
        r = verify_svg(svg, q.verifier_view())
        if r.status != "ok":
            rej += 1
            k = r.reason.split(":")[0][:40]
            reasons[k] = reasons.get(k, 0) + 1
            continue
        acc += 1
        try:
            cross_check(r, spec)
            if qt == "read_value":
                import json
                want = json.loads(spec.read_text())["intended"]["answer"]
                max_err = max(max_err, abs(r.answer - want))
        except CrossCheckError as e:
            mism.append(str(e))
    out = {"n": n, "accepted": acc, "rejected": rej, "truncated_axis_charts": int(trunc),
           "mismatches": len(mism), "agreement": (acc - len(mism)) / acc if acc else 0.0,
           "max_abs_read_error": max_err, "reject_reasons": reasons, "mismatch_detail": mism[:5]}
    if mism and raise_on_mismatch:
        raise CrossCheckError(f"{len(mism)} verifier/generator disagreements: {mism[:3]}")
    return out
