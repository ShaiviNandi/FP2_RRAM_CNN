#!/usr/bin/env bash
# Readout-scheme study: sense {split, single} x ADC full scale {tile, bitline}
# at two operating points, 6-bit ADC, full CIFAR-10 test set, B = 32..256.
#   low-R:  R_LRS 543 ohm  (r-scale 1),   Rs 20 ohm
#   high-R: R_LRS 54.3 kohm (r-scale 100), Rs 835 ohm
set -u
cd "$(dirname "$0")"
DATA=~/cifar_data
mkdir -p results/csv results/logs results/json
step() { echo; echo "=== $1 ==="; }

step "1 self-tests"
python3 analog_eval.py --self-test > results/logs/selftest_analog_2026-11-24.log 2>&1
grep -q "SELF-TEST PASSED" results/logs/selftest_analog_2026-11-24.log || {
  echo "analog_eval self-test FAILED: results/logs/selftest_analog_2026-11-24.log"; exit 1; }
python3 hw_model.py --self-test > results/logs/selftest_hw_2026-11-24.log 2>&1
grep -q "SELF-TEST PASSED" results/logs/selftest_hw_2026-11-24.log || {
  echo "hw_model self-test FAILED: results/logs/selftest_hw_2026-11-24.log"; exit 1; }
echo "PASSED"

step "2 accuracy, 8 configurations"
for PT in cur new; do
  if [ "$PT" = cur ]; then DEV="--r-scale 1 --r-sense 20"; else DEV="--r-scale 100 --r-sense 835"; fi
  for SENSE in split single; do
    for GRAN in tile bitline; do
      TAG=sense_${SENSE}_${GRAN}_${PT}
      echo "--- $TAG"
      python3 -u analog_eval.py --sweep 32,64,128,256 --ckpt-pattern "python/qat_b{B}.pth" \
        --adc-bits 6 --data-dir "$DATA" --max-images 0 \
        --sense $SENSE --adc-fs-granularity $GRAN $DEV \
        --out-csv results/csv/${TAG}.csv 2>&1 | tee results/logs/${TAG}.log || exit 1
    done
  done
done

step "3 hardware cost of each readout, M=128, 6-bit"
for SENSE in split single; do
  for REF in shared bitline; do
    python3 hw_model.py --layers-csv results/csv/bench_b128.csv \
      --power-csv results/csv/ngspice_b128_summary.csv --tile-m 128 --adc-bits 6 \
      --sense $SENSE --adc-ref $REF \
      --report results/json/hw_b128_6b_${SENSE}_${REF}.json \
      > results/logs/hw_b128_6b_${SENSE}_${REF}.log 2>&1 || exit 1
    echo "$SENSE/$REF:"; grep -E "pJ/MAC|TOPS/W|per tile:" results/logs/hw_b128_6b_${SENSE}_${REF}.log
  done
done

step "4 summary"
python3 - <<'PY'
import csv, glob, os
for f in sorted(glob.glob("results/csv/sense_*.csv")):
    rows = list(csv.DictReader(open(f)))
    if not rows: continue
    print(f"{os.path.basename(f):34s}  B    ideal  raw    corrected")
    for r in rows:
        print(f"{'':34s}  {r['block_size']:4s} {r['acc_ideal']:6s} {r['acc_analog']:6s} {r['acc_corrected']}")
PY
echo; echo "DONE"
