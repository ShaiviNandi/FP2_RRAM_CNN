#!/usr/bin/env bash
# Drift sweep, read-back refresh policy only (M=128, 1 min to 1 year, and the
# sigma_nu sweep at 1 year).
#   bash run_readback_2026-11-26.sh 2>&1 | tee results/logs/run_readback_2026-11-26.log
set -u
cd "$(dirname "$0")"
DATA=~/cifar_data
CK="python/qat_b{B}.pth"
DES="--sense single --r-scale 100 --r-sense 835 --adc-fs-granularity tile"
fail() { echo "FAILED: $1"; exit 1; }
have() { [ -s "results/csv/$1.csv" ] && echo "skip: results/csv/$1.csv already exists"; }
grep -q "num = (D_nom \* D_nom).sum(0)" analog_eval.py || fail "analog_eval.py does not have the fixed read-back gain"
ACT="--act-bits 4 --act-clip $(tr -d '[:space:]' < results/act_choice.txt)"
ALPHA="--alpha-bits 4"
echo "activations: $ACT   alpha: 4 bits"

echo; echo "=== read-back refresh, M=128, 1 min .. 1 y  $(date +%H:%M)"
have fu_drift_fine_rb_a4 || python3 -u analog_eval.py --sweep 128 --ckpt-pattern "$CK" --data-dir "$DATA" \
  --max-images 0 --adc-bits 6 $DES $ACT $ALPHA --drift 60,600,3600,21600,86400,2592000,31536000 \
  --drift-modes recalib --drift-seeds 3 \
  --out-csv results/csv/fu_drift_fine_rb_a4.csv 2>&1 | tee results/logs/fu_drift_fine_rb_a4.log || fail "drift"

echo; echo "=== read-back refresh vs spread of nu (sigma_nu 0 and 0.008), M=128, 1 y  $(date +%H:%M)"
for NS in 0 0.008; do
  have fu_drift_nusig${NS}_rb_a4 || python3 -u analog_eval.py --sweep 128 --ckpt-pattern "$CK" --data-dir "$DATA" \
    --max-images 0 --adc-bits 6 $DES $ACT $ALPHA --drift 31536000 --nu-sigma $NS \
    --drift-modes recalib --drift-seeds 3 \
    --out-csv results/csv/fu_drift_nusig${NS}_rb_a4.csv 2>&1 | tee results/logs/fu_drift_nusig${NS}_rb_a4.log || fail "drift nu-sigma $NS"
done
echo DONE "$(date +%H:%M)"
