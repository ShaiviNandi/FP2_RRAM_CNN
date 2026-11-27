#!/usr/bin/env bash
# Checks 4-bit activation quantization on the locked design at M=128 for three
# clip rules and writes the chosen rule to results/act_choice.txt.
#   bash run_gate_act4_2026-11-24.sh
set -u
cd "$(dirname "$0")"
DATA=~/cifar_data
DES="--sense single --r-scale 100 --r-sense 835 --adc-fs-granularity tile"
mkdir -p results/csv results/logs
rm -f results/act_choice.txt
python3 analog_eval.py --self-test > results/logs/gate_selftest.log 2>&1
grep -q "SELF-TEST PASSED" results/logs/gate_selftest.log || { echo "self-test FAILED: results/logs/gate_selftest.log"; exit 1; }
for CLIP in max 99.99 99.9; do
  echo "=== 4-bit activations, clip $CLIP  $(date +%H:%M)"
  python3 -u analog_eval.py --sweep 128 --ckpt-pattern "python/qat_b{B}.pth" --adc-bits 6 \
    --data-dir "$DATA" --max-images 0 $DES --act-bits 4 --act-clip $CLIP \
    --out-csv results/csv/gate_act4_clip$CLIP.csv 2>&1 | grep -E "activations:|digital-exact|raw readout|gain calibration  :" || exit 1
done
python3 - <<'PY'
import csv
REF_IDEAL, REF_CORR = 92.81, 92.72      # M=128, full-precision activations
best = None
print("\nclip     ceiling(act4)  calibrated(act4)  loss vs 92.72")
for clip in ("max", "99.99", "99.9"):
    r = next(csv.DictReader(open(f"results/csv/gate_act4_clip{clip}.csv")))
    ce, co = float(r["acc_ideal"]), float(r["acc_corrected"])
    print(f"{clip:>6}   {ce:12.2f}   {co:15.2f}   {REF_CORR - co:+12.2f}")
    if best is None or co > best[1]:
        best = (clip, co)
loss = REF_CORR - best[1]
print(f"\nbest clip: {best[0]}  ({best[1]:.2f}%, loss {loss:.2f} pt)")
if loss <= 0.5:
    open("results/act_choice.txt", "w").write(best[0] + "\n")
    print("PASS -> results/act_choice.txt written. Run run_overnight_2026-11-24.sh.")
elif loss <= 1.0:
    print("BORDERLINE (0.5-1.0 pt) -> paste this output before going on.")
else:
    print("FAIL (> 1 pt) -> stop. Options: 4-bit activation QAT inside W5, or 2x4-bit slicing.")
PY
