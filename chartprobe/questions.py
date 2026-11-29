"""Question templates and generator-side expected answers.

Deliberately has no dependency on generator.py (generator imports this module).
All targets are drawn from the first TARGET_POOL categories, so the question and its answer
stay identical when a factor (label_clutter) adds more categories.
"""
from __future__ import annotations

import numpy as np

from .config import QuestionSpec, TARGET_POOL

JSON_READ = 'Respond ONLY with strict JSON of the form {"answer": <number>}.'
JSON_LABEL = 'Respond ONLY with strict JSON of the form {"answer": "<category label>"}.'
JSON_LABEL_DIFF = ('Respond ONLY with strict JSON of the form '
                   '{"answer": "<category label>", "difference": <number>}.')
JSON_INT = 'Respond ONLY with strict JSON of the form {"answer": <integer>}.'


def make_question(seed: int, qtype: str, ds: dict, with_diff: bool = False) -> QuestionSpec:
    rng = np.random.Generator(np.random.PCG64([int(seed), 7]))
    cats = ds["categories"][:TARGET_POOL]
    vals = ds["values"][:TARGET_POOL]
    qid = f"q{seed}-{qtype}"
    if qtype == "read_value":
        t = cats[int(rng.integers(0, len(cats)))]
        prompt = f"What is the value of {t} in this chart? {JSON_READ}"
        return QuestionSpec(question_id=qid, qtype=qtype, targets=[t], prompt=prompt,
                            answer_format="number")
    if qtype == "compare":
        idx = [(i, j) for i in range(len(cats)) for j in range(i + 1, len(cats))]
        good = [p for p in idx if abs(vals[p[0]] - vals[p[1]]) >= 25]
        if good:
            i, j = good[int(rng.integers(0, len(good)))]
        else:  # fall back to the most separated pair (verifier may still reject it -> resample)
            i, j = max(idx, key=lambda p: abs(vals[p[0]] - vals[p[1]]))
        if rng.random() < 0.5:
            i, j = j, i
        a, b = cats[i], cats[j]
        extra = " Also give the difference between the two values." if with_diff else ""
        prompt = (f"Which is larger, {a} or {b}?{extra} "
                  f"{JSON_LABEL_DIFF if with_diff else JSON_LABEL}")
        return QuestionSpec(question_id=qid, qtype=qtype, targets=[a, b], with_diff=with_diff,
                            prompt=prompt, answer_format="label")
    if qtype == "count_above":
        s = sorted(vals)
        gaps = [(s[k + 1] - s[k], k) for k in range(len(s) - 1)]
        _, k = max(gaps)
        thr = round((s[k] + s[k + 1]) / 2.0, 1)
        names = ", ".join(cats)
        prompt = (f"A dashed horizontal line in the chart is labeled with its value. "
                  f"Considering only these categories: {names}. How many of them have a value "
                  f"above {thr:g}? {JSON_INT}")
        return QuestionSpec(question_id=qid, qtype=qtype, targets=list(cats), threshold=thr,
                            prompt=prompt, answer_format="integer")
    raise ValueError(f"unknown question type {qtype!r}")


def expected_answer(q: QuestionSpec, categories: list[str], values: list[float]):
    """Generator-side answer straight from the data (used only for later cross-checking)."""
    v = dict(zip(categories, values))
    if q.qtype == "read_value":
        return float(v[q.targets[0]])
    if q.qtype == "compare":
        a, b = q.targets
        return a if v[a] > v[b] else b
    if q.qtype == "count_above":
        return int(sum(v[t] > q.threshold for t in q.targets))
    raise ValueError(q.qtype)
