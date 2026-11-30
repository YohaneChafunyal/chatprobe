# Verifier mutation testing

59 valid charts mutated; **511 of 511 mutants killed (score 100.0%)**. A mutant is killed when the verifier rejects the corrupted chart or the cross-check raises. Control charts that failed before mutation: 0.

| mutant | what is broken | applied | killed by rejection | killed by cross-check | survived |
|---|---|---|---|---|---|
| `value_error` | bar/point drawn at a wrong height (or compared pair swapped) | 59 | 0 | 59 | 0 |
| `label_renamed` | target category label text corrupted | 59 | 59 | 0 | 0 |
| `label_swap` | two category labels swapped | 38 | 1 | 37 | 0 |
| `tick_label_corrupt` | one y-axis tick label mis-printed | 59 | 59 | 0 | 0 |
| `axis_rescale_x2` | all y-axis labels doubled | 40 | 20 | 20 | 0 |
| `ticks_removed` | y-axis ticks missing | 59 | 59 | 0 | 0 |
| `threshold_moved` | dashed line drawn at the wrong height | 20 | 20 | 0 | 0 |
| `duplicate_label` | two categories share the same label | 59 | 59 | 0 | 0 |
| `bar_removed` | a data mark missing | 59 | 59 | 0 | 0 |
| `labels_misaligned` | all category labels shifted by one slot | 59 | 59 | 0 | 0 |
