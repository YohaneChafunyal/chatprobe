# Walkthrough video script (about 6 minutes) and slide outline

Record the terminal plus the browser. Use the Docker image so the viewer sees the judges' environment.

## Scenes
| time | show | say |
|---|---|---|
| 0:00 | Title slide | Problem: AI assistants read dashboards and misreads are silent and confident. We find which chart design choice breaks a model and at what level. |
| 0:30 | `docker build -t chartprobe .` then `docker run --rm -v "$PWD/out:/out" chartprobe` | One command, offline, no keys. It generates charts, verifies them, runs mock models and writes a report. |
| 1:30 | Open one SVG next to its PNG; show `rect.bar`, `line.ytick` in the source | We draw SVG directly, so the structure is clean and parseable. |
| 2:00 | Show a baseline vs a hard pair (e.g. font 16px vs 5px) side by side | A pair differs in exactly one factor. Same data, same question. |
| 2:30 | `chartprobe verify` output; open `rejected.jsonl` | The verifier recovers answers from the SVG alone, never from the generator. It rejects ambiguous questions; 100% agreement on accepted charts. |
| 3:15 | `chartprobe mutation --n 60` | We deliberately break charts. 511 of 511 broken versions are caught. |
| 3:45 | `chartprobe rebuild-check` | Two builds from scratch: every file byte-identical. |
| 4:15 | Report: breaking-point table, paired McNemar table, failure gallery | Headline: "model X fails when font size goes from 9px to 7px (p=..., N of M pairs flipped)". Use the REAL run here. |
| 5:15 | Manual audit result | A human read 30 random charts blind: N of 30 agree with the verifier. |
| 5:40 | Limitations + how to add a factor | Synthetic charts, one style, free-tier limits. A new factor needs one registry entry and one drawing hook. |

## Slide outline (fit to the hackathon template's headings)
1. Problem and practical impact (dashboard misreads)  2. Image family and task design  3. Pipeline diagram
4. Independent verifier and rejection rules  5. Difficulty factors and the paired test  6. Validity evidence (200-chart agreement, mutation, manual audit)
7. Repeatability (Docker, rebuild-check, CI)  8. Results: breaking points and paired failures (real models)  9. Failure gallery  10. Limitations, next steps, tools/models declared

Be honest on slide 8: say how many trials and which models; label any mock result as a demo.
