# Bug and fix log (documented fixes)

Every problem found while building and running ChartProbe, how it was caught, and the fix. All were found by
the automated tests or by inspecting generated output, not by manual correction of dataset files.

| # | Problem | How it was caught | Fix |
|---|---|---|---|
| 1 | Pair guard flagged a difference between paired charts that was legitimate: the answer *tolerance* follows the axis tick step, which changes with axis truncation. | `test_mock_end_to_end_and_cache` raised `PairGuardError` | Guard compares the intended **answer and type**, not the tolerance. |
| 2 | `bar_gap` has no visual effect on line charts, so those "pairs" were byte-identical images. This would corrupt the image-hash cache and make a meaningless pair. | Mock evaluation became non-deterministic (cache collision) | `bar_gap` is bar-only (`Factor.chart_types`); line trials skip it. Evaluator refuses datasets with identical PNGs. |
| 3 | Low axis-truncation levels rounded the axis start back down to 0, so a "truncated" chart equalled the baseline or its neighbour. | `test_no_identical_images_in_dataset` | Finer tick step on truncated axes; value floor raised to 40; generation rejects and resamples any trial whose conditions render identically. |
| 4 | Hand-built test chart used a bar exactly midway between two ticks. | `test_verifier_accepts_clean_handbuilt` | Not a bug: the verifier's "equally readable as two values" rule correctly rejected it; the test data was changed. |
| 5 | Wilson interval could fall a rounding error outside its own point estimate, giving a negative error bar and crashing the report. | Small-demo end-to-end test | Interval clamped to contain the estimate; plot clipped defensively. |
| 6 | Breaking-point table printed "none" both for "no breaking point" and for the `data_labels` level literally named "none". | Reading the published demo report | "no break" label. |
| 7 | Permanent API errors (wrong model name, bad key) were retried 5 times per chart. | CI run with a retired model name | Fail fast on HTTP 400/401/403/404. |
| 8 | A free-tier per-minute quota (429) crashed the run. | CI run against the Gemini free tier | Requests-per-minute pacing (`--rpm`), server "retry in Ns" hints honoured. |
| 9 | A free-tier **daily** quota (20 requests/day/model) was retried for 29 minutes. | CI run | Daily-quota detection: stop cleanly, keep cached progress; `--max-calls` budget; resumable cache restored between CI runs. |

External / environment issues (not code bugs): the model `gemini-2.0-flash` was retired by the provider (404); GitHub Pages must be
enabled in repo settings; re-running a single failed job duplicates the Pages artifact (start a new run instead).
