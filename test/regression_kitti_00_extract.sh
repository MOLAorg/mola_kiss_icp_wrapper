#!/usr/bin/env bash
# Regression test: KISS-ICP on the KITTI 00 fragment of mola_test_datasets must
# register every scan and end close to the ground truth.
#
# Usage: regression_kitti_00_extract.sh <cli> <rawlog> <output.tum>
set -euo pipefail
CLI=$1
RAWLOG=$2
OUT=$3

rm -f "$OUT"
"$CLI" --input-rawlog "$RAWLOG" --num-threads 1 --output-tum-path "$OUT"

# One pose per scan (3 scans), the last one within 10 cm of the ground truth:
awk '
  /^#/ { next }
  { n++; x = $2; y = $3; z = $4 }
  END {
    gx = 1.437575; gy = 0.032056; gz = 0.019091
    err = sqrt((x - gx)^2 + (y - gy)^2 + (z - gz)^2)
    printf("poses=%d final_error=%.4f m\n", n, err)
    if (n != 3) { print "FAIL: expected 3 poses"; exit 1 }
    if (err > 0.10) { print "FAIL: final pose too far from the ground truth"; exit 1 }
    print "OK"
  }' "$OUT"
