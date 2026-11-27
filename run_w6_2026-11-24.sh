#!/usr/bin/env bash
# Device variability on the locked design: blind vs measured-alpha
# calibration, 5 programmed chips x 4 sigmas x 4 block sizes. Each seed is one
# chip; both modes use the same chip.
set -u
cd "$(dirname "$0")"
DATA=~/cifar_data
CK="python/qat_b{B}.pth"
DES="--sense single --r-scale 100 --r-sense 835 --adc-fs-granularity tile"
SIGMAS=0.05,0.1,0.15,0.2
SEEDS=5
mkdir -p results/csv results/logs
echo "=== self-test  $(date +%H:%M)"
python3 analog_eval.py --self-test > results/logs/w6_selftest.log 2>&1
grep -q "SELF-TEST PASSED" results/logs/w6_selftest.log || { echo "self-test FAILED: results/logs/w6_selftest.log"; exit 1; }
echo PASSED

for B in 32 64 128 256; do
  OUT=results/csv/w6_variability_b$B.csv
  if [ -s "$OUT" ]; then echo "skip: $OUT exists"; continue; fi
  echo; echo "=== B=$B  $(date +%H:%M)"
  python3 -u analog_eval.py --sweep $B --ckpt-pattern "$CK" --adc-bits 6 \
    --data-dir "$DATA" --max-images 0 $DES \
    --variability $SIGMAS --variability-seeds $SEEDS --variability-modes blind,measured \
    --out-csv $OUT 2>&1 | tee results/logs/w6_variability_b$B.log || exit 1
done

echo; echo "=== Table III (mean +/- std over $SEEDS chips)  $(date +%H:%M)"
python3 - <<'PY'
import csv, glob
base = {int(r["block_size"]): float(r["acc_corrected"])
        for r in csv.DictReader(open("results/csv/final_acc_nowire.csv"))}
ceil = {int(r["block_size"]): float(r["acc_ideal"])
        for r in csv.DictReader(open("results/csv/final_acc_nowire.csv"))}
rows = {}
for f in sorted(glob.glob("results/csv/w6_variability_b*.csv")):
    for r in csv.DictReader(open(f)):
        rows[(int(r["block_size"]), float(r["sigma"]))] = r
MK = lambda r: "measured" if r.get("measured") else "wverify"   # old CSVs: wverify
cell = lambda r, k: f"{float(r[k]):.2f} $\\pm$ {float(r[k + '_sd']):.2f}"
print("LaTeX rows for tab:variability  (M | sigma=0 | 5% blind | 10% blind | 20% blind | 20% measured-alpha)")
worst = 0.0
for M in (32, 64, 128, 256):
    r5, r10, r20 = rows.get((M, 0.05)), rows.get((M, 0.1)), rows.get((M, 0.2))
    if not (r5 and r10 and r20): continue
    print(f"        {M:<3} & {base[M]:.2f} & {cell(r5,'blind')} & {cell(r10,'blind')} & {cell(r20,'blind')} & {cell(r20,MK(r20))} \\\\ \\hline")
    worst = max(worst, base[M] - float(r20["blind"]))
print(f"\nWorst blind loss at sigma=20% vs sigma=0: {worst:.2f} points")
print("\nFull sweep (for the figure):  M  sigma  blind  sd  measured-alpha  sd")
for (M, s), r in sorted(rows.items()):
    print(f"  {M:4d} {s:5.2f} {float(r['blind']):6.2f} {float(r['blind_sd']):4.2f} "
          f"{float(r[MK(r)]):6.2f} {float(r[MK(r)+'_sd']):4.2f}")
PY
echo DONE
