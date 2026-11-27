#!/usr/bin/env bash
# Locked design with the 4-bit activation DAC: FP32 accuracy, correction-code
# width, multiply and TIA energy, wires, BatchNorm baseline, ADC sweep, access
# transistor, drift, readout table and variability. Steps whose CSV exists are
# skipped.
#   ALPHA_BITS=8 bash run_overnight_2026-11-24.sh
set -u
cd "$(dirname "$0")"
DATA=~/cifar_data
CK="python/qat_b{B}.pth"
DES="--sense single --r-scale 100 --r-sense 835 --adc-fs-granularity tile"
WIRES="--r-wl 0.5 --r-drv 50 --r-bl 0.5"
SW="--sweep 32,64,128,256 --ckpt-pattern $CK --data-dir $DATA --max-images 0"
mkdir -p results/csv results/logs results/json
have() { [ -s "results/csv/$1.csv" ] && echo "skip: results/csv/$1.csv already exists"; }
step() { echo; echo "=== $1 ===  $(date +%H:%M)"; }
fail() { echo "FAILED: $1"; exit 1; }

[ -s results/act_choice.txt ] || fail "no results/act_choice.txt: run run_gate_act4_2026-11-24.sh first (it writes the file only on PASS)"
CLIP=$(tr -d '[:space:]' < results/act_choice.txt)
ACT="--act-bits 4 --act-clip $CLIP"
echo "activations: 4-bit, clip $CLIP"

step "0 self-tests"
python3 analog_eval.py --self-test > results/logs/ov_selftest_analog.log 2>&1
grep -q "SELF-TEST PASSED" results/logs/ov_selftest_analog.log || fail "analog_eval self-test"
python3 wire_mesh.py > results/logs/ov_selftest_wire.log 2>&1 || fail "wire_mesh self-test"
python3 bn_baseline.py --self-test > results/logs/ov_selftest_bn.log 2>&1 || fail "bn_baseline self-test"
python3 hw_model.py --self-test > results/logs/ov_selftest_hw.log 2>&1
grep -q "SELF-TEST PASSED" results/logs/ov_selftest_hw.log || fail "hw_model self-test"
echo "all PASSED"

step "1 W9: FP32 accuracy"
[ -s results/logs/ov_w9_fp32.log ] && grep -q "FP32" results/logs/ov_w9_fp32.log && echo "skip: done" || \
  python3 eval_fp32.py --checkpoint python/resnet18_cifar10_fp32.pth --data-dir "$DATA" \
    2>&1 | tee results/logs/ov_w9_fp32.log || fail W9

step "2 W11: stored-alpha bits (float, 4, 6, 8), 4-bit activations"
for AB in 0 4 6 8; do
  have ov_acc_alpha$AB || python3 -u analog_eval.py $SW --adc-bits 6 $DES $ACT --alpha-bits $AB \
    --out-csv results/csv/ov_acc_alpha$AB.csv 2>&1 | tee results/logs/ov_acc_alpha$AB.log || fail "W11 alpha $AB"
done
if [ -n "${ALPHA_BITS:-}" ]; then AB=$ALPHA_BITS; else
AB=$(python3 - <<'PY'
import csv
f = {int(r["block_size"]): float(r["acc_corrected"]) for r in csv.DictReader(open("results/csv/ov_acc_alpha0.csv"))}
for b in (4, 6, 8):
    q = {int(r["block_size"]): float(r["acc_corrected"]) for r in csv.DictReader(open(f"results/csv/ov_acc_alpha{b}.csv"))}
    if max(abs(q[m] - f[m]) for m in f) <= 0.30:   # the paper's significance threshold
        print(b); break
else:
    print(8)
PY
)
fi
echo "$AB" > results/alpha_choice.txt
ALPHA="--alpha-bits $AB"
echo "stored alpha: $AB bits (ALPHA_BITS if set, else smallest of 4/6/8 within 0.3 pt of float at every M; 8 if none)"

step "3 W10 + W13: correction multiply and TIA alternative ($AB-bit alpha)"
for M in 32 64 128 256; do
  python3 hw_model.py --layers-csv results/csv/bench_b$M.csv --tile-m $M --adc-bits 6 \
    --sense single --r-scale 100 --r-sense 835 --alpha-bits $AB \
    --power-csv results/csv/ngspice_b128_single_highR_summary.csv \
    --report results/json/hw_b${M}_ov.json > results/logs/ov_hw_b$M.log 2>&1 || fail "hw M=$M"
  echo "M=$M:"; grep -E "pJ/MAC|TOPS/W|energy shares|always-on|correction multiply it" results/logs/ov_hw_b$M.log
done

step "4 W2: wires, closed-form and mesh-fitted constant"
for WC in loading mesh; do
  have ov_acc_wire_$WC || python3 -u analog_eval.py $SW --adc-bits 6 $DES $ACT $ALPHA $WIRES \
    --wire-correction $WC --out-csv results/csv/ov_acc_wire_$WC.csv 2>&1 \
    | grep -v "mesh .*cached" | tee results/logs/ov_acc_wire_$WC.log || fail "wires $WC"
done

step "5 BatchNorm baseline, without and with wires"
have ov_bn_nowire || python3 -u bn_baseline.py --sweep 32,64,128,256 --ckpt-pattern "$CK" \
  --data-dir "$DATA" $DES $ACT $ALPHA --out-csv results/csv/ov_bn_nowire.csv 2>&1 \
  | tee results/logs/ov_bn_nowire.log || fail "BN"
have ov_bn_wire || python3 -u bn_baseline.py --sweep 32,64,128,256 --ckpt-pattern "$CK" \
  --data-dir "$DATA" $DES $ACT $ALPHA $WIRES --out-csv results/csv/ov_bn_wire.csv 2>&1 \
  | grep -v "mesh .*cached" | tee results/logs/ov_bn_wire.log || fail "BN wires"

step "6 ADC resolution sweep (Table V)"
have ov_adc_sweep || python3 -u analog_eval.py $SW --adc-sweep 4,5,6,8 $DES $ACT $ALPHA \
  --out-csv results/csv/ov_adc_sweep.csv 2>&1 | tee results/logs/ov_adc_sweep.log || fail "ADC sweep"

step "7 W3: access transistor in series"
for RA in 1000 3000; do
  have ov_acc_raccess$RA || python3 -u analog_eval.py $SW --adc-bits 6 $DES $ACT $ALPHA \
    --r-access $RA --out-csv results/csv/ov_acc_raccess$RA.csv 2>&1 \
    | tee results/logs/ov_acc_raccess$RA.log || fail "W3 $RA"
done

step "8 W7: drift (1 s, 1 day, 1 month, 1 year) and sigma_nu at 1 year"
for M in 128 32; do
  have ov_drift_b$M || python3 -u analog_eval.py --sweep $M --ckpt-pattern "$CK" --data-dir "$DATA" \
    --max-images 0 --adc-bits 6 $DES $ACT $ALPHA --drift 1,86400,2592000,31536000 --drift-seeds 3 \
    --out-csv results/csv/ov_drift_b$M.csv 2>&1 | tee results/logs/ov_drift_b$M.log || fail "drift M=$M"
done
for NS in 0.001 0.004 0.008 0.016; do
  have ov_drift_nusigma_$NS || python3 -u analog_eval.py --sweep 128 --ckpt-pattern "$CK" \
    --data-dir "$DATA" --max-images 0 --adc-bits 6 $DES $ACT $ALPHA --drift 31536000 \
    --drift-seeds 3 --nu-sigma $NS --out-csv results/csv/ov_drift_nusigma_$NS.csv 2>&1 \
    | tee results/logs/ov_drift_nusigma_$NS.log || fail "nu-sigma $NS"
done

step "9 readout table, three comparison rows"
for CFG in "lowR_split:--sense split --r-scale 1 --r-sense 20" \
           "lowR_single:--sense single --r-scale 1 --r-sense 20" \
           "highR_split:--sense split --r-scale 100 --r-sense 835"; do
  TAG=ov_rr_${CFG%%:*}; FLAGS=${CFG#*:}
  have $TAG || python3 -u analog_eval.py $SW --adc-bits 6 $FLAGS --adc-fs-granularity tile \
    $ACT $ALPHA --out-csv results/csv/$TAG.csv 2>&1 | tee results/logs/$TAG.log || fail "$TAG"
done

step "10 W6: variability, 5 chips x 4 sigmas"
for B in 32 64 128 256; do
  have ov_w6_b$B || python3 -u analog_eval.py --sweep $B --ckpt-pattern "$CK" --data-dir "$DATA" \
    --max-images 0 --adc-bits 6 $DES $ACT $ALPHA --variability 0.05,0.1,0.15,0.2 \
    --variability-seeds 5 --variability-modes blind,measured \
    --out-csv results/csv/ov_w6_b$B.csv 2>&1 | tee results/logs/ov_w6_b$B.log || fail "W6 B=$B"
done

step "11 summary"
python3 - <<'PY'
import csv, glob, os
def rows(f):
    p = f"results/csv/{f}.csv"
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []
def acc_table(f):
    r = rows(f)
    if not r: return
    print(f"{f:24s} " + "  ".join(f"M{x['block_size']}: {float(x['acc_ideal']):.2f}/{float(x['acc_analog']):.2f}/{float(x['acc_corrected']):.2f}" for x in r)
          + "   (ceiling/raw/calibrated)")
ab = open("results/alpha_choice.txt").read().strip()
print(open("results/logs/ov_w9_fp32.log").read().strip().splitlines()[-1])
for f in ["ov_acc_alpha0", "ov_acc_alpha4", "ov_acc_alpha6", "ov_acc_alpha8"]: acc_table(f)
print(f"chosen alpha bits: {ab}  -> headline = ov_acc_alpha{ab}")
for f in ["ov_acc_wire_loading", "ov_acc_wire_mesh", "ov_acc_raccess1000", "ov_acc_raccess3000",
          "ov_rr_lowR_split", "ov_rr_lowR_single", "ov_rr_highR_split"]: acc_table(f)
for f in ["ov_bn_nowire", "ov_bn_wire"]:
    for x in rows(f): print(f"{f:24s} M{x['block_size']}: BN {float(x['bn']):.2f}  ours {float(x['corrected']):.2f}  raw {float(x['raw']):.2f}  ceiling {float(x['ideal']):.2f}")
for x in rows("ov_adc_sweep"): print(f"ADC  M{x['block_size']} {int(x['adc_bits']) or 'exact'}: {float(x['acc_corrected']):.2f}")
for f in sorted(glob.glob("results/csv/ov_drift_*.csv")):
    for x in csv.DictReader(open(f)):
        print(f"{os.path.basename(f)[:-4]:24s} M{x['block_size']} t={x['t_label']:>6}: stale {float(x['stale']):.2f}  recalib {float(x['recalib']):.2f}  raw {float(x['raw']):.2f}  ceiling {float(x['acc_ideal']):.2f}")
for f in sorted(glob.glob("results/csv/ov_w6_b*.csv")):
    for x in csv.DictReader(open(f)):
        print(f"W6 M{x['block_size']} sigma {float(x['sigma']):.2f}: blind {float(x['blind']):.2f} +/- {float(x['blind_sd']):.2f}   measured {float(x['measured']):.2f} +/- {float(x['measured_sd']):.2f}")
PY
echo; echo "DONE  $(date +%H:%M)"
