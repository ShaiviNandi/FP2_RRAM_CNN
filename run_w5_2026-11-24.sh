#!/usr/bin/env bash
# QAT over three seeds per block size (30 epochs FP32, 10 epochs FP2 QAT,
# final-epoch weights), then evaluation of each network on the locked design.
# Needs results/act_choice.txt and results/alpha_choice.txt. Finished
# trainings and evaluations are skipped.
set -u
cd "$(dirname "$0")"
DATA=~/cifar_data
DES="--sense single --r-scale 100 --r-sense 835 --adc-fs-granularity tile"
mkdir -p results/csv results/logs python
fail() { echo "FAILED: $1"; exit 1; }
[ -s results/act_choice.txt ] && [ -s results/alpha_choice.txt ] || fail "run run_overnight_2026-11-24.sh first"
ACT="--act-bits 4 --act-clip $(tr -d '[:space:]' < results/act_choice.txt)"
ALPHA="--alpha-bits $(tr -d '[:space:]' < results/alpha_choice.txt)"
echo "evaluation: $ACT $ALPHA"

python3 qat_finetune_fp2.py --self-test > results/logs/w5_selftest.log 2>&1 || fail "qat self-test (results/logs/w5_selftest.log)"

for S in 0 1 2; do
  for B in 32 64 128 256; do
    OUT=python/qat_b${B}_s$S.pth
    if [ -s "$OUT" ]; then echo "skip: $OUT exists"; else
      echo; echo "=== train B=$B seed $S  $(date +%H:%M)"
      python3 -u qat_finetune_fp2.py --dataset cifar10 --data-dir "$DATA" \
        --pretrain-epochs 30 --epochs 10 --lr 0.01 --batch-size 256 \
        --block-size $B --scale-mode e8m0 --seed $S --select last \
        --out-checkpoint $OUT --log-csv results/csv/w5_qat_b${B}_s$S.csv \
        2>&1 | grep -E "epoch 10/|\[qat\] epoch|FP32 baseline|FP2 QAT|Saved" \
        | tee results/logs/w5_train_b${B}_s$S.log || fail "train B=$B s=$S"
    fi
  done
  CSV=results/csv/w5_eval_s$S.csv
  if [ -s "$CSV" ]; then echo "skip: $CSV exists"; else
    echo; echo "=== evaluate seed $S on the locked design  $(date +%H:%M)"
    python3 -u analog_eval.py --sweep 32,64,128,256 --ckpt-pattern "python/qat_b{B}_s$S.pth" \
      --data-dir "$DATA" --max-images 0 --adc-bits 6 $DES $ACT $ALPHA \
      --out-csv $CSV 2>&1 | tee results/logs/w5_eval_s$S.log || fail "eval s=$S"
  fi
done

python3 - <<'PY'
import csv, json, statistics as st
print("\nW5: mean +/- std over 3 seeds (final-epoch checkpoints)")
print(f"{'M':>4}  {'FP32':>14}  {'ceiling (act4)':>16}  {'calibrated':>16}  {'raw':>16}")
for M in (32, 64, 128, 256):
    f32 = [json.load(open(f"python/qat_b{M}_s{s}_meta.json"))["acc_fp32"] for s in range(3)]
    rows = [next(r for r in csv.DictReader(open(f"results/csv/w5_eval_s{s}.csv")) if int(r["block_size"]) == M)
            for s in range(3)]
    g = lambda k: [float(r[k]) for r in rows]
    fmt = lambda v: f"{st.mean(v):6.2f} +/- {st.stdev(v):.2f}"
    print(f"{M:>4}  {fmt(f32):>14}  {fmt(g('acc_ideal')):>16}  {fmt(g('acc_corrected')):>16}  {fmt(g('acc_analog')):>16}")
PY
echo DONE
