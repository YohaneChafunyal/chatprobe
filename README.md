# ChartProbe

A **visual task factory**: it draws synthetic bar and line charts as SVG, asks questions about them,
verifies every answer by **re-parsing the saved SVG** (never by reusing generator logic), evaluates
vision-language models, and reports the difficulty level at which each model's accuracy breaks.
Because the code makes every chart, ground truth is known without trusting another AI.

```
pip install -e ".[all]"          # model SDKs are optional extras: anthropic | openai | gemini
chartprobe demo                  # offline end-to-end run with mock models (~15 s)
chartprobe selfcheck --n 200     # verifier-vs-generator agreement on 200 random charts

chartprobe generate --n-trials 50 --seed 123 --out data/
chartprobe verify   --data data/
chartprobe evaluate --data data/ --models anthropic:claude-sonnet-4-5 openai:gpt-4o gemini:gemini-2.0-flash
chartprobe report   --data data/ --out report/        # -> report/index.html
```
API keys come from `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY` (or `GOOGLE_API_KEY`).
`--models mock:strong mock:mid mock:weak` uses the offline MockAdapter.

## Run it in Docker (standardized environment)
```
docker build -t chartprobe .
docker run --rm -v "$PWD/out:/out" chartprobe        # offline demo, no API keys -> out/demo_run/report/index.html
docker run --rm chartprobe chartprobe rebuild-check
bash scripts/validate.sh                              # regenerates all validation evidence into validation/
```
See `docs/TECHNICAL.md` (design, declarations, evidence), `docs/BUG_LOG.md`, `docs/DEMO_SCRIPT.md`, and `validation/`.
`chartprobe mutation` deliberately breaks valid charts and checks the verifier catches each one.

## Evidence map (how this project is meant to be judged)

| Criterion | Where to look |
|---|---|
| Repeatability | `chartprobe rebuild-check` builds the dataset twice from scratch and compares a SHA-256 manifest of every SVG, spec and jsonl file (tested). `generate` with the same `--seed` always rebuilds the same tasks. |
| Validity | (1) `chartprobe verify`: the SVG-only verifier re-checked against the generator, any mismatch raises; `chartprobe selfcheck --n 200` gives the agreement rate. (2) **Manual check:** `chartprobe audit --data data/ --n 30` writes a *blind* sheet (`data/audit/audit.html`, no answers shown); fill in `answers.csv` by eye, then `chartprobe audit-score --data data/` reports human-vs-verifier agreement, which the report includes. |
| Variation | 2 chart types, 3 question types, 6 difficulty factors (3-5 levels each), distractor series, rotated labels, truncated axes. |
| Originality | Paired one-factor tests + exact McNemar + failure gallery (report section 3 and 5). |
| Impact and communication | "Why this matters" section below and at the top of the report. |

## Why this matters
Business dashboards drive decisions (revenue by region, incident counts, forecast vs actual) and AI assistants are
increasingly asked to read them. Misreads are silent: a model that is off by a tick or miscounts regions above
target sounds as confident as one that is right. The factors tested here are everyday dashboard design choices:
truncated axes exaggerate differences, dense gridlines and second series add noise, small fonts and crowded or
rotated labels are common on wallboards and phones, and removed data labels force estimation. A misread value
becomes a wrong budget call, a missed SLA breach or a wrong "which is bigger" conclusion. Knowing *which* design
choice breaks a model, and at what level, says when a human must check the number and how to design charts that
both people and machines read correctly.

## Design

| module | role |
|---|---|
| `generator.py` | base dataset + direct SVG drawing; `generate(seed, chart_type, factors)` is byte-reproducible (`PCG64`) |
| `factors.py` | registry of difficulty factors, each an ordered ladder (level 0 = baseline) |
| `questions.py` | `read_value`, `compare` (optionally "by how much"), `count_above` (visible dashed, labeled threshold) |
| `pairs.py` | trial/pair construction, the **one-factor guard**, resampling on rejection |
| `verifier.py` | **standalone** SVG-only answer recovery (imports nothing from the package; enforced by an AST test) |
| `evaluator.py` | adapters (Anthropic, OpenAI, Gemini, Mock), temperature 0, JSON-only, one retry on malformed output, tenacity backoff, thread pool, on-disk cache keyed by `(model, image sha256, prompt)` |
| `analysis.py`, `report.py` | Wilson CIs, breaking points, exact McNemar, heatmaps, failure gallery, dataset health |

Output layout of `generate`: `charts/*.svg|json`, `items.jsonl` (one row per chart+question, with the
verifier's recovered answer and tolerance), `pairs.jsonl`, `rejected.jsonl`, `health.json`.

### Semantic SVG
`rect.bar[data-series]`, `circle.point` + `polyline.line`, `line.ytick` + adjacent `text.ytick-label`,
`text.xlabel` (rotated labels carry their anchor in `x` and a `transform`), `text.datalabel`,
`line.threshold` (dashed) + `text.threshold-label`, `line.grid`. Distractor series use different
classes (`distractor`, `distractor-point`) so they never contaminate recovery.

### The verifier
1. Parse SVG. 2. Fit pixel-y -> value by linear regression over `ytick` lines and their label text
(this is what makes truncated axes work); report the residual. 3. Read bar tops / marker centres.
4. Match marks to categories by x-proximity to `xlabel` anchors. 5. Recompute the answer; the
threshold is read from the drawn dashed line. `cross_check()` (the only reader of the spec JSON) compares
with the generator's intended answer and **raises `CrossCheckError`** on any disagreement; `generate` calls it for
every accepted chart, so a mismatch stops the run.

It **rejects** (status `rejected`, reason logged to `rejected.jsonl`) when: calibration residual > 0.5 % of
axis range; two compared values differ by < one tick interval; any counted value is within 2 % (of axis range)
of the threshold; a target label is duplicated, overlaps a neighbour or cannot be matched uniquely; a
read target sits within 1 px of the midpoint between two adjacent gridlines/ticks (my concrete reading of
"equally readable as two values"); fewer than two ticks. Tolerance for numeric answers = **half the smallest tick interval**.

## Paired tests (the core idea)
A *trial* = one seed, one chart type, one question. Its charts are the baseline plus every
`(factor, level>0)`. A *pair* = two charts of the same trial that differ in **exactly one factor level**
(adjacent levels along each ladder, plus baseline-vs-hardest). Same data, same categories, same question.
`guard_one_factor` diffs the two spec files and raises if more or fewer than one factor differs or the data differs.
If A is right and B wrong, that factor change caused the failure. The report counts the four outcomes
and runs an **exact McNemar test** (two-sided binomial on the discordant pairs). If the verifier rejects *any*
chart of a trial, the whole trial is resampled with a new sub-seed, so A and B always share data and the
dataset size stays constant. Rejection rate per factor level is reported. A trial whose "factor change"
yields a byte-identical SVG is also rejected/resampled.

**Factors that change data layout** (`label_clutter`): every seed makes a 16-category base dataset and a chart
shows its first *n*. Questions only target the first 5 categories (and `count_above` lists them in the
prompt), so targets and answers are identical across levels; the y-axis is recomputed from the visible data
as a real plotting tool would. The baseline has 5 categories, so the 5-12 category range is covered by the
clutter ladder (5, 8, 12, 16). `bar_gap` is bar-chart-only (it cannot change a line chart), so line trials skip it.

## Adding a difficulty factor
1. Add a field to `RenderParams` (`config.py`) whose default is the baseline.
2. Register one entry in `factors.py`: `register(Factor("name", levels, labels, apply_fn))`, where `apply_fn(params, value)` sets the field.
3. Honour the field in `generator.draw_svg` (the one drawing hook).
Pairs, analysis, report and tests pick it up automatically. Level 0 must equal the baseline (a test checks this).
An optional two-factor *interaction* pair exists but is **off by default** (`generate --interaction`, clearly labelled
`kind=interaction`, excluded from the main analysis).

## Scoring
Model answers are parsed as strict JSON (`{"answer": ...}`), then compared to the **verifier's** answer:
numeric within tolerance, label exact (case-insensitive), count exact integer. Unparseable output = wrong, tagged `parse_error`.

## Limitations
- Synthetic charts only, one visual style (one colour, DejaVu Sans, 800x500 raster); no pie/scatter/stacked charts.
- Results depend on prompt wording, rendering size and the SVG rasteriser; the numeric tolerance (half a tick) is loose by design.
- The baseline shows all data labels (first rung of the `data_labels` ladder), which makes reading values easy until labels are removed.
- Category labels are short (4 chars) so label overlap is a deliberate effect of density/font, not of long strings.
- Per-test McNemar p-values are not multiplicity-corrected; with small `--n-trials` pairs are underpowered.
- Mock results demonstrate the pipeline only; they say nothing about real models.
- The 1 px gridline-midpoint rejection rule is an interpretation of the spec wording.
