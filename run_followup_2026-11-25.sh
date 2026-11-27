#!/usr/bin/env bash
# Wires and BN at the chosen correction-code width, the hardware model, and
# the drift sweep at M=128 (once / read-back refresh / time-law update).
#   ALPHA_BITS=4 bash run_followup_2026-11-25.sh
set -u
cd "$(dirname "$0")"
DATA=~/cifar_data
CK="python/qat_b{B}.pth"
DES="--sense single --r-scale 100 --r-sense 835 --adc-fs-granularity tile"
WIRES="--r-wl 0.5 --r-drv 50 --r-bl 0.5"
SW="--sweep 32,64,128,256 --ckpt-pattern $CK --data-dir $DATA --max-images 0"
fail() { echo "FAILED: $1"; exit 1; }
have() { [ -s "results/csv/$1.csv" ] && echo "skip: results/csv/$1.csv already exists"; }
[ -n "${ALPHA_BITS:-}" ] || fail "set ALPHA_BITS=4 or ALPHA_BITS=8"
AB=$ALPHA_BITS
ACT="--act-bits 4 --act-clip $(tr -d '[:space:]' < results/act_choice.txt)"
ALPHA="--alpha-bits $AB"
echo "$AB" > results/alpha_choice.txt
echo "activations: $ACT   alpha: $AB bits"

if [ "$AB" != "8" ]; then
  echo; echo "=== wires and BN with $AB-bit alpha  $(date +%H:%M)"
  for WC in loading mesh; do
    have fu_acc_wire_${WC}_a$AB || python3 -u analog_eval.py $SW --adc-bits 6 $DES $ACT $ALPHA $WIRES \
      --wire-correction $WC --out-csv results/csv/fu_acc_wire_${WC}_a$AB.csv 2>&1 \
      | grep -v "mesh .*cached" | tee results/logs/fu_acc_wire_${WC}_a$AB.log || fail "wires $WC"
  done
  have fu_bn_nowire_a$AB || python3 -u bn_baseline.py --sweep 32,64,128,256 --ckpt-pattern "$CK" \
    --data-dir "$DATA" $DES $ACT $ALPHA --out-csv results/csv/fu_bn_nowire_a$AB.csv 2>&1 \
    | tee results/logs/fu_bn_nowire_a$AB.log || fail "BN"
  have fu_bn_wire_a$AB || python3 -u bn_baseline.py --sweep 32,64,128,256 --ckpt-pattern "$CK" \
    --data-dir "$DATA" $DES $ACT $ALPHA $WIRES --out-csv results/csv/fu_bn_wire_a$AB.csv 2>&1 \
    | grep -v "mesh .*cached" | tee results/logs/fu_bn_wire_a$AB.log || fail "BN wires"
fi

echo; echo "=== hardware model, $AB-bit alpha  $(date +%H:%M)"
hw() {  # tag, M, power csv, flags
  python3 hw_model.py --layers-csv results/csv/bench_b$2.csv --tile-m $2 --adc-bits 6 --alpha-bits $AB \
    --power-csv "$3" $4 --report results/json/hw_$1.json > results/logs/hw_$1.log 2>&1 || fail "hw $1"
  echo "$1:"; grep -E "pJ/MAC|TOPS/W|energy shares|always-on|multiply it|per tile:" results/logs/hw_$1.log
}
for M in 32 64 128 256; do
  hw fu_b${M}_a$AB $M results/csv/ngspice_b128_single_highR_summary.csv "--sense single --r-scale 100 --r-sense 835"
done
hw fu_rr_lowR_split_a$AB  128 results/csv/ngspice_b128_summary.csv             "--sense split  --r-scale 1   --r-sense 20"
hw fu_rr_lowR_single_a$AB 128 results/csv/ngspice_b128_single_lowR_summary.csv "--sense single --r-scale 1   --r-sense 20"
hw fu_rr_highR_split_a$AB 128 results/csv/ngspice_b128_split_highR_summary.csv "--sense split  --r-scale 100 --r-sense 835"

echo; echo "=== drift: stale vs read-back vs time-law alpha(t), M=128, 1 min .. 1 y  $(date +%H:%M)"
have fu_drift_fine_a$AB || python3 -u analog_eval.py --sweep 128 --ckpt-pattern "$CK" --data-dir "$DATA" \
  --max-images 0 --adc-bits 6 $DES $ACT $ALPHA --drift 60,600,3600,21600,86400,2592000,31536000 \
  --drift-modes stale,recalib,timelaw --drift-seeds 3 \
  --out-csv results/csv/fu_drift_fine_a$AB.csv 2>&1 | tee results/logs/fu_drift_fine_a$AB.log || fail "drift"

echo; echo "=== drift: time-law floor vs spread of nu (sigma_nu 0 and 0.008), M=128, 1 y  $(date +%H:%M)"
for NS in 0 0.008; do
  have fu_drift_nusig${NS}_a$AB || python3 -u analog_eval.py --sweep 128 --ckpt-pattern "$CK" --data-dir "$DATA" \
    --max-images 0 --adc-bits 6 $DES $ACT $ALPHA --drift 31536000 --nu-sigma $NS \
    --drift-modes stale,recalib,timelaw --drift-seeds 3 \
    --out-csv results/csv/fu_drift_nusig${NS}_a$AB.csv 2>&1 | tee results/logs/fu_drift_nusig${NS}_a$AB.log || fail "drift nu-sigma $NS"
done
echo DONE "$(date +%H:%M)"
