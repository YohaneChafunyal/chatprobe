#!/usr/bin/env bash
# Regenerates every piece of automated validation evidence into ./validation (or $1).
set -euo pipefail
OUT="${1:-validation}"
mkdir -p "$OUT"
python -m pytest -q 2>&1 | tee "$OUT/pytest.log"
chartprobe selfcheck --n 200 | tee "$OUT/selfcheck_200_charts.json"
chartprobe rebuild-check --n-trials 12 | tee "$OUT/rebuild_check.txt"
chartprobe mutation --n 60 --out "$OUT" > /dev/null
echo "validation evidence written to $OUT"
