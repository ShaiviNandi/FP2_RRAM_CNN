#!/usr/bin/env bash
# Validation runs for the locked design: R_LRS 54.3 kohm (r-scale 100),
# Rs 835 ohm, sign-weighted single readout, tile ADC full scale, 6-bit ADC.
#   1  batch-independent ADC full-scale fit and batch-size check
#   2  network accuracy with wire resistance
#   3  ngspice array power at the design point, then hw_model
#   4  BatchNorm-recalibration baseline
#   5  ADC resolution sweep
# Outputs: results/csv/final_*.csv, results/logs/final_*.log.
set -u
cd "$(dirname "$0")"
DATA=~/cifar_data
CK="python/qat_b{B}.pth"
DES="--sense single --r-scale 100 --r-sense 835 --adc-fs-granularity tile"
WIRES="--r-wl 0.5 --r-drv 50 --r-bl 0.5"
mkdir -p results/csv results/logs results/json
step() { echo; echo "=== $1 ===  $(date +%H:%M)"; }
fail() { echo "FAILED: $1"; exit 1; }
# Re-running the script skips every step whose CSV already exists.
have() { [ -s "results/csv/$1.csv" ] && echo "skip: results/csv/$1.csv already exists"; }

step "0 self-tests"
python3 analog_eval.py --self-test  > results/logs/final_selftest_analog.log 2>&1
grep -q "SELF-TEST PASSED" results/logs/final_selftest_analog.log || fail "analog_eval self-test (results/logs/final_selftest_analog.log)"
python3 wire_mesh.py                > results/logs/final_selftest_wire.log 2>&1 || fail "wire_mesh self-test"
python3 bn_baseline.py --self-test  > results/logs/final_selftest_bn.log 2>&1 || fail "bn_baseline self-test"
python3 hw_model.py --self-test     > results/logs/final_selftest_hw.log 2>&1
grep -q "SELF-TEST PASSED" results/logs/final_selftest_hw.log || fail "hw_model self-test"
python3 ngspice_full_sweep.py --self-test > results/logs/final_selftest_ngspice.log 2>&1 || fail "ngspice self-test (is ngspice installed?)"
echo "all PASSED"

step "1a accuracy, no wires, new ADC fit (B = 32..256)"
have final_acc_nowire || python3 -u analog_eval.py --sweep 32,64,128,256 --ckpt-pattern "$CK" --adc-bits 6 \
  --data-dir "$DATA" --max-images 0 $DES \
  --out-csv results/csv/final_acc_nowire.csv 2>&1 | tee results/logs/final_acc_nowire.log || fail 1a

step "1b batch-size independence at M=128 (batch 64 and 256; 128 is in 1a)"
for BS in 64 256; do
  have final_acc_nowire_b128_bs${BS} || python3 -u analog_eval.py --sweep 128 --ckpt-pattern "$CK" --adc-bits 6 \
    --data-dir "$DATA" --max-images 0 $DES --batch-size $BS \
    --out-csv results/csv/final_acc_nowire_b128_bs${BS}.csv 2>&1 | tee results/logs/final_acc_nowire_b128_bs${BS}.log || fail 1b
done

step "2 mesh solver speed on this machine (projected build time)"
python3 wire_mesh.py --bench 8

step "2a W2: accuracy with wire resistance, paper's loading gain"
have final_acc_wire_loading || python3 -u analog_eval.py --sweep 32,64,128,256 --ckpt-pattern "$CK" --adc-bits 6 \
  --data-dir "$DATA" --max-images 0 $DES $WIRES --wire-correction loading \
  --out-csv results/csv/final_acc_wire_loading.csv 2>&1 | tee results/logs/final_acc_wire_loading.log || fail 2a

step "2b W2: same, gain fitted to the compile-time mesh coefficients"
have final_acc_wire_mesh || python3 -u analog_eval.py --sweep 32,64,128,256 --ckpt-pattern "$CK" --adc-bits 6 \
  --data-dir "$DATA" --max-images 0 $DES $WIRES --wire-correction mesh \
  --out-csv results/csv/final_acc_wire_mesh.csv 2>&1 | tee results/logs/final_acc_wire_mesh.log || fail 2b

step "3a ngspice array power, M=128, single readout, High-R (resumable)"
have ngspice_b128_single_highR_summary || python3 -u ngspice_full_sweep.py --checkpoint python/qat_b128.pth --cifar-arch \
  --num-classes 10 --calib-dataset cifar10 --calib-dir "$DATA" --skip-first-last \
  --tile-m 128 --max-positions 32 --sense single --r-scale 100 --r-sense 835 \
  --out-jsonl results/ngspice_b128_single_highR.jsonl \
  --out-csv results/csv/ngspice_b128_single_highR_summary.csv \
  2>&1 | tee results/logs/final_ngspice.log || fail 3a

step "3b hardware model on the measured array power"
python3 hw_model.py --layers-csv results/csv/bench_b128.csv --tile-m 128 --adc-bits 6 \
  --sense single --r-scale 100 --r-sense 835 \
  --power-csv results/csv/ngspice_b128_single_highR_summary.csv \
  --report results/json/hw_b128_final.json > results/logs/final_hw_b128.log 2>&1 || fail 3b
grep -E "pJ/MAC|TOPS/W|per tile:|settling|ADC per|uJ|latency" results/logs/final_hw_b128.log
for M in 32 64 256; do
  python3 hw_model.py --layers-csv results/csv/bench_b${M}.csv --tile-m $M --adc-bits 6 \
    --sense single --r-scale 100 --r-sense 835 \
    --power-csv results/csv/ngspice_b128_single_highR_summary.csv \
    --report results/json/hw_b${M}_final.json > results/logs/final_hw_b${M}.log 2>&1 || fail 3b
  echo "M=$M:"; grep -E "pJ/MAC|TOPS/W" results/logs/final_hw_b${M}.log
done

step "4a BN-recalibration baseline, no wires"
have final_bn_nowire || python3 -u bn_baseline.py --sweep 32,64,128,256 --ckpt-pattern "$CK" --data-dir "$DATA" \
  $DES --out-csv results/csv/final_bn_nowire.csv 2>&1 | tee results/logs/final_bn_nowire.log || fail 4a

step "4b BN-recalibration baseline, with wires (mesh coefficients come from the cache)"
have final_bn_wire || python3 -u bn_baseline.py --sweep 32,64,128,256 --ckpt-pattern "$CK" --data-dir "$DATA" \
  $DES $WIRES --out-csv results/csv/final_bn_wire.csv 2>&1 | tee results/logs/final_bn_wire.log || fail 4b

step "5 ADC resolution sweep at the design point, no wires (Table V)"
have final_adc_sweep || python3 -u analog_eval.py --sweep 32,64,128,256 --ckpt-pattern "$CK" --adc-sweep 4,5,6,8 \
  --data-dir "$DATA" --max-images 0 $DES \
  --out-csv results/csv/final_adc_sweep.csv 2>&1 | tee results/logs/final_adc_sweep.log || fail 5

step "summary"
python3 - <<'PY'
import csv, glob, os
for f in ["final_acc_nowire", "final_acc_nowire_b128_bs64", "final_acc_nowire_b128_bs256",
          "final_acc_wire_loading", "final_acc_wire_mesh"]:
    p = f"results/csv/{f}.csv"
    if not os.path.exists(p): continue
    print(f"{f:30s}  B    ideal  raw    corrected")
    for r in csv.DictReader(open(p)):
        print(f"{'':30s}  {r['block_size']:4s} {r['acc_ideal']:6s} {r['acc_analog']:6s} {r['acc_corrected']}")
for f in ["final_bn_nowire", "final_bn_wire"]:
    p = f"results/csv/{f}.csv"
    if not os.path.exists(p): continue
    rows = list(csv.DictReader(open(p)))
    print(f"{f:30s}  " + "  ".join(rows[0].keys()))
    for r in rows: print(f"{'':30s}  " + "  ".join(str(v) for v in r.values()))
PY
echo; echo "DONE  $(date +%H:%M)"
