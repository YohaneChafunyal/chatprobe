# ChartProbe: technical explanation (Track 2: Visual Problem & Model Evaluation)

## 1. Visual problem and practical impact
**Image family:** synthetic business charts (bar and line) rendered from SVG.
**Problem:** AI assistants are increasingly asked to read dashboards (revenue by region, incident counts, forecast vs actual).
Misreads are silent and confident. ChartProbe finds *which design choice* (truncated axis, dense gridlines and a distractor
series, small fonts, crowded or rotated labels, narrow bar gaps, removed data labels) makes a model misread, and *at what
level* accuracy breaks, so teams know when a human must check the number and how to design charts that people and machines
both read correctly. Because the code draws every chart, ground truth is known without trusting another AI.

## 2. Pipeline
```
seed -> base dataset (16 categories) -> question (read_value | compare | count_above)
     -> baseline chart + one chart per (factor, level)   [SVG + spec JSON]
     -> SVG-only VERIFIER recovers the answer (no generator code), rejects ambiguous questions
     -> cross-check against the generator's intended answer (mismatch = hard error)
     -> pairs (differ in exactly ONE factor level; guard diffs the spec files)
     -> render PNG (cairosvg, deterministic) -> model adapters (Anthropic / OpenAI / Gemini / Mock)
     -> score against the VERIFIER's answer -> accuracy curves, breaking points, exact McNemar, failure gallery
```

## 3. Key design decisions
- **SVG drawn directly (no matplotlib):** clean, semantically classed elements (`rect.bar`, `circle.point`, `line.ytick`, ...), so the verifier parses geometry instead of guessing.
- **Independent verifier:** `verifier.py` imports nothing from the package (enforced by an AST test). It fits pixel-y to value by regression over the y-axis ticks, which is why truncated axes work, and reports the residual.
- **Reject, don't guess:** ambiguous questions (near-ties, a value within 2% of the threshold, duplicate/overlapping labels, value midway between gridlines, calibration residual > 0.5% of range, fewer than two ticks) are dropped, logged to `rejected.jsonl`, and the whole trial is resampled so A and B always share data.
- **Paired design:** for each trial, charts differ in exactly one factor level with the same data and question. If A is right and B wrong, that factor change caused the failure. Exact McNemar test on discordant pairs.
- **Scoring against the verifier:** numeric within half the smallest tick interval, label exact (case-insensitive), count exact. Unparseable output is wrong and tagged `parse_error`.
- **Determinism:** `numpy` PCG64 seeds; same seed + factors give byte-identical SVG/spec; `rebuild-check` proves this with a SHA-256 manifest.

## 4. Task variation strategy
2 chart types x 3 question types x 6 difficulty factors (3 to 5 levels each) = 21 charts per bar trial and 17 per line trial
(`bar_gap` is bar-only), each trial on a fresh random dataset (different category pool, values, decimals). Factors are
changed one at a time from a clean baseline; an optional two-factor interaction pair exists but is off by default.
A new factor needs one registry entry and one drawing hook (see README).

## 5. Assumptions
Baseline = 5 categories, 16 px font, zero-based axis, gap 0.5, all data labels shown. Question targets come from the first 5
categories so answers stay identical when `label_clutter` adds categories. Numeric tolerance (half a tick) is deliberately
loose, so failures are real misreads, not rounding. The "1 px gridline-midpoint" rejection rule is our interpretation of
"equally readable as two values".

## 6. Reused components
`numpy`, `pandas`, `scipy` (exact binomial test for McNemar), `matplotlib` (report figures only, never test charts), `cairosvg`
(SVG to PNG), `pydantic`, `tenacity`, `pytest`; vendor SDKs `anthropic`, `openai`, `google-genai` loaded lazily.

## 7. Tools and models declared
- **AI coding assistant:** Claude (Anthropic) was used in conversation to design and draft the code, tests and documentation in this
  repository. *[TEAM: confirm and add names/roles; state which parts you reviewed and ran.]*
- **Models evaluated:** *[TEAM: fill from your real run, e.g. `gemini:gemini-3.8-flash` on the free tier; add any other model.]*
  Offline `mock:*` models exist only to demonstrate the pipeline; their results are labelled DEMO in the report.
- **Infrastructure:** GitHub Actions (tests, demo, Docker build, optional evaluation) and GitHub Pages (demo report). API keys are read from environment variables / repository secrets only.

## 8. Validation evidence (`validation/`, regenerate with `scripts/validate.sh`)
| Evidence | Result |
|---|---|
| Test suite (`pytest.log`) | all tests pass (seed reproducibility, one-factor guard, verifier, rejection cases, AST independence, mock end-to-end, report) |
| Verifier vs generator on 200 random charts, 102 with truncated axes (`selfcheck_200_charts.json`) | 195 accepted, 0 mismatches, agreement 100%, max read error 0.0017 value units |
| Repeatability (`rebuild_check.txt`) | two from-scratch builds: 460 files byte-identical |
| Mutation testing of the verifier (`mutation_report.md`) | 10 mutant types, 511 of 511 killed; a sanity test shows the harness does report survivors when the checker is weakened |
| Rejections (`rejected.jsonl`, report section 6) | per-factor-level rejection rates reported |
| Documented fixes (`docs/BUG_LOG.md`) | 9 issues, each with cause and fix |
| **Manual audit** | *[TEAM: run `chartprobe audit` / `audit-score`; paste "N/30 agree" here]* |
| **Real-model findings** | *[TEAM: paste breaking points and the headline McNemar results from the real run]* |

## 9. Limitations
Synthetic charts, one visual style (one colour, one font, 800x500); no pie/scatter/stacked charts. Results depend on prompt
wording, rendering size and the SVG rasteriser. The baseline shows data labels (first rung of that ladder). McNemar p-values
are not multiplicity-corrected, and small `--n-trials` runs are underpowered; free-tier API quotas limit run size.
PNG output depends on the installed cairo library (recorded in `environment.json`); SVG/spec bytes do not.

## 10. Mapping to judging criteria
Repeatability: Docker image, one-command demo, `rebuild-check`, CI. Validity: SVG-only verifier, cross-check, 200-chart agreement,
mutation testing, blind manual audit. Variation / novelty: 6 factors with ladders and the paired failure test. Impact: dashboard
misreads (section 1).
