#!/usr/bin/env bash
# Re-runs the main sweeps from this folder. Checkpoints: python/qat_b{32,64,128,256}.pth;
# CIFAR-10 is downloaded once to ~/cifar_data.
#     bash ./run_revision_2026-11-18.sh
set -o pipefail
S="$PWD"
DATA=~/cifar_data
mkdir -p "$S/results/json" "$S/results/csv" "$S/results/logs" "$DATA"

step() { echo; echo "=== $* ==="; }

python3 -c "import numpy, torch, torchvision" 2>/dev/null || {
  echo "PyTorch is missing. Run:  pip3 install --user torch torchvision"; exit 1; }
python3 -c "import torch; print('torch', torch.__version__, '| GPU:', torch.cuda.is_available())"

step "1/6 hw_model self-test"
python3 hw_model.py --self-test | tail -3 | grep -q PASSED || { echo "hw_model self-test FAILED"; exit 1; }
echo "PASSED"

step "2/6 energy per image, Tables II and IV"
python3 hw_model.py --layers-csv results/csv/bench_b32.csv  --tile-m 32  --adc-bits 8 --power-csv results/csv/ngspice_full_summary.csv --report results/json/hw_b32_8bit.json > results/logs/hw_b32_8bit.log 2>&1
python3 hw_model.py --layers-csv results/csv/bench_b32.csv  --tile-m 32  --adc-bits 6 --power-csv results/csv/ngspice_full_summary.csv --report results/json/hw_b32.json  > results/logs/hw_b32.log  2>&1
python3 hw_model.py --layers-csv results/csv/bench_b64.csv  --tile-m 64  --adc-bits 6 --power-csv results/csv/ngspice_b128_summary.csv --report results/json/hw_b64.json  > results/logs/hw_b64.log  2>&1
python3 hw_model.py --layers-csv results/csv/bench_b128.csv --tile-m 128 --adc-bits 6 --power-csv results/csv/ngspice_b128_summary.csv --report results/json/hw_b128.json > results/logs/hw_b128.log 2>&1
python3 hw_model.py --layers-csv results/csv/bench_b256.csv --tile-m 256 --adc-bits 6 --power-csv results/csv/ngspice_b128_summary.csv --report results/json/hw_b256.json > results/logs/hw_b256.log 2>&1
for f in hw_b32_8bit hw_b32 hw_b64 hw_b128 hw_b256; do
  echo "--- $f"; grep -E "total .* MACs|TOPS/W" "results/logs/$f.log"
done

step "3/6 CIFAR-10 in $DATA (downloads ~170 MB once)"
python3 -c "
import torchvision
for train in (True, False):
    torchvision.datasets.CIFAR10('$DATA', train=train, download=True)
print('CIFAR-10 ready')" || exit 1

step "4/6 analog_eval self-test"
python3 analog_eval.py --self-test > results/logs/selftest_analog_2026-11-18.log 2>&1
grep -q "SELF-TEST PASSED" results/logs/selftest_analog_2026-11-18.log || {
  echo "analog_eval self-test FAILED, see results/logs/selftest_analog_2026-11-18.log"; exit 1; }
echo "PASSED"

step "5/6 accuracy at 6-bit ADC, calibrated full scale (Table IX, Table II)"
python3 -u analog_eval.py --sweep 32,64,128,256 --ckpt-pattern "python/qat_b{B}.pth" \
  --adc-bits 6 --data-dir "$DATA" --max-images 0 \
  --out-csv results/csv/acc_6bit_calibrated.csv 2>&1 | tee results/logs/acc_6bit_calibrated.log || exit 1

step "6/6 ADC resolution sweep, calibrated full scale (Table V)"
python3 -u analog_eval.py --sweep 32,64,128,256 --ckpt-pattern "python/qat_b{B}.pth" \
  --adc-sweep 4,5,6,8 --data-dir "$DATA" --max-images 0 \
  --out-csv results/csv/adc_sweep_calibrated.csv 2>&1 | tee results/logs/adc_sweep_calibrated.log || exit 1

echo; echo "DONE. New results: results/csv/acc_6bit_calibrated.csv, results/csv/adc_sweep_calibrated.csv"
