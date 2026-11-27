#!/usr/bin/env bash
# Readout-scheme comparison (split vs single, low-R vs high-R) with the
# batch-independent ADC fit and measured array power.
set -u
cd "$(dirname "$0")"
DATA=~/cifar_data
CK="python/qat_b{B}.pth"
mkdir -p results/csv results/logs results/json
have() { [ -s "results/csv/$1.csv" ] && echo "skip: results/csv/$1.csv already exists"; }
step() { echo; echo "=== $1 ===  $(date +%H:%M)"; }

step "1 accuracy, three non-proposed readouts, new ADC fit"
for CFG in "lowR_split:--sense split --r-scale 1 --r-sense 20" \
           "lowR_single:--sense single --r-scale 1 --r-sense 20" \
           "highR_split:--sense split --r-scale 100 --r-sense 835"; do
  TAG=rr_${CFG%%:*}; FLAGS=${CFG#*:}
  have $TAG || python3 -u analog_eval.py --sweep 32,64,128,256 --ckpt-pattern "$CK" \
    --adc-bits 6 --data-dir "$DATA" --max-images 0 $FLAGS --adc-fs-granularity tile \
    --out-csv results/csv/$TAG.csv 2>&1 | tee results/logs/$TAG.log || exit 1
done

step "2 ngspice array power, M=128: low-R single and high-R split"
have ngspice_b128_single_lowR_summary || python3 -u ngspice_full_sweep.py --checkpoint python/qat_b128.pth \
  --cifar-arch --num-classes 10 --calib-dataset cifar10 --calib-dir "$DATA" --skip-first-last \
  --tile-m 128 --max-positions 32 --sense single --r-scale 1 --r-sense 20 \
  --out-jsonl results/ngspice_b128_single_lowR.jsonl \
  --out-csv results/csv/ngspice_b128_single_lowR_summary.csv 2>&1 | tail -8 || exit 1
have ngspice_b128_split_highR_summary || python3 -u ngspice_full_sweep.py --checkpoint python/qat_b128.pth \
  --cifar-arch --num-classes 10 --calib-dataset cifar10 --calib-dir "$DATA" --skip-first-last \
  --tile-m 128 --max-positions 32 --sense split --r-scale 100 --r-sense 835 \
  --out-jsonl results/ngspice_b128_split_highR.jsonl \
  --out-csv results/csv/ngspice_b128_split_highR_summary.csv 2>&1 | tail -8 || exit 1

step "3 hardware model, M=128, 6-bit, each readout on its own measured power"
run_hw() {  # tag, power csv, flags
  python3 hw_model.py --layers-csv results/csv/bench_b128.csv --tile-m 128 --adc-bits 6 \
    --power-csv "$2" $3 --report results/json/hw_b128_$1.json > results/logs/hw_b128_$1.log 2>&1 || exit 1
  echo "$1:"; grep -E "pJ/MAC|TOPS/W|per tile:" results/logs/hw_b128_$1.log
}
run_hw rr_lowR_split   results/csv/ngspice_b128_summary.csv              "--sense split  --r-scale 1   --r-sense 20"
run_hw rr_lowR_single  results/csv/ngspice_b128_single_lowR_summary.csv  "--sense single --r-scale 1   --r-sense 20"
run_hw rr_highR_split  results/csv/ngspice_b128_split_highR_summary.csv  "--sense split  --r-scale 100 --r-sense 835"

step "4 summary"
python3 - <<'PY'
import csv
for t in ["rr_lowR_split", "rr_lowR_single", "rr_highR_split", "final_acc_nowire"]:
    rows = list(csv.DictReader(open(f"results/csv/{t}.csv")))
    print(f"{t:18s} cost " + "  ".join(f"M{r['block_size']}:{float(r['acc_corrected'])-float(r['acc_ideal']):+.2f}" for r in rows)
          + "   raw@128 " + next(r['acc_analog'] for r in rows if r['block_size'] == '128'))
PY
echo DONE
