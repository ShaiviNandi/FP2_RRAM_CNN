#!/usr/bin/env python3
"""bn_baseline.py
BatchNorm recalibration as a competing baseline (TODO item N2).

Usage:
    python3 bn_baseline.py --self-test

    python3 bn_baseline.py --sweep 32,64,128,256 --data-dir ./data         --max-images 0 --adc-bits 6 --out-csv bn_baseline.csv"""
import argparse
import csv
import sys

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T

import analog_eval as ae


# =============================================================================
def train_loader(data_dir, n_images, batch, dataset="cifar10"):
    """Calibration images, drawn from the TRAIN split."""
    cls_name, mean, std, _ = ae.DATASETS[dataset]
    tfm = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    ds = getattr(torchvision.datasets, cls_name)(
        root=data_dir, train=True, download=True, transform=tfm)
    if n_images and n_images < len(ds):
        # Stride rather than truncate. cifar_loader does the same for the test
        # split, for the reason given there: these sets are class-ordered in
        # places, so the first N images can cover only a few classes.
        idx = list(range(0, len(ds), max(len(ds) // n_images, 1)))[:n_images]
        ds = torch.utils.data.Subset(ds, idx)
    return torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False,
                                       num_workers=2)


def recalibrate_bn(model, loader, device, max_batches=None):
    """Re-estimate BN running statistics on the crossbar's own activations."""
    bns = [m for m in model.modules()
           if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]
    if not bns:
        raise SystemExit("no BatchNorm layers found -- BN recalibration does "
                         "not apply to this model")
    for m in bns:
        m.reset_running_stats()
        m.momentum = None          # cumulative average over all batches seen
        m.train()

    with torch.no_grad():
        for i, (x, _) in enumerate(loader):
            if max_batches and i >= max_batches:
                break
            model(x.to(device, non_blocking=True))

    for m in bns:
        m.eval()
    return len(bns)


# =============================================================================
def compare(ckpt, block, args, device):
    """Four numbers at one tile height."""
    test = ae.cifar_loader(args.data_dir, args.max_images, args.batch_size,
                           args.dataset)[0]
    calib = train_loader(args.data_dir, args.calib_images, args.batch_size,
                         args.dataset)

    out = {}
    for label, mode in (("ideal", "ideal"), ("raw", "analog"),
                        ("corrected", "corrected")):
        m = ae.build_model(ckpt, args.num_classes, device)
        ae.convert_model(m, block, args.tile_k, args.r_sense, args.vread,
                         args.scale_mode, device,
                         skip_first_last=not args.no_skip_first_last,
                         mode=mode, verbose=False, adc_bits=args.adc_bits,
                         dtype=ae.DTYPE[args.dtype])
        # Same ADC policy as analog_eval.py: full scale fitted on training
        # images and frozen (no-op for 'ideal', which has no ADC).
        ae.prepare_adc(m, args, device)
        out[label] = ae.top1(m, test, device)
        del m

    # BN recalibration applied to the raw path -- the whole point is that it
    # is an alternative to the per-column correction, not an addition to it.
    m = ae.build_model(ckpt, args.num_classes, device)
    ae.convert_model(m, block, args.tile_k, args.r_sense, args.vread,
                     args.scale_mode, device,
                     skip_first_last=not args.no_skip_first_last,
                     mode="analog", verbose=False, adc_bits=args.adc_bits,
                     dtype=ae.DTYPE[args.dtype])
    # The ADC references are fitted before BN recalibration, so the
    # recalibration passes see a realistic converter, and fitted again after
    # it, because new BN statistics change the inputs of every later layer.
    ae.prepare_adc(m, args, device)
    n_bn = recalibrate_bn(m, calib, device, args.calib_batches)
    ae.prepare_adc(m, args, device)
    out["bn"] = ae.top1(m, test, device)
    del m

    out.update(block_size=block, n_bn_layers=n_bn,
               bn_gap=out["ideal"] - out["bn"],
               corrected_gap=out["ideal"] - out["corrected"],
               bn_recovers=out["bn"] - out["raw"])
    return out


# =============================================================================
def self_test():
    """Checks the recalibration mechanics without needing a checkpoint."""
    print("=" * 62)
    print("SELF-TEST")
    print("=" * 62)
    net = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.BatchNorm2d(4),
                        nn.ReLU()).eval()
    bn = net[1]
    bn.running_mean.fill_(99.0)          # deliberately wrong statistics
    bn.running_var.fill_(99.0)

    x = torch.randn(8, 3, 8, 8) * 3.0 + 5.0
    loader = [(x, None), (x * 1.1, None)]
    n = recalibrate_bn(net, loader, torch.device("cpu"))
    print(f"  [1] found and recalibrated {n} BN layer(s)")
    assert n == 1

    print(f"  [2] running_mean moved off the poisoned value: "
          f"{bn.running_mean.abs().max():.4f} (was 99.0)")
    assert bn.running_mean.abs().max() < 50.0, "statistics were not re-estimated"

    print(f"  [3] BN layers returned to eval mode: {not bn.training}")
    assert not bn.training

    assert torch.allclose(bn.weight, torch.ones_like(bn.weight))
    assert torch.allclose(bn.bias, torch.zeros_like(bn.bias))
    print("  [4] affine weight/bias untouched (retraining-free)")

    print("\n" + "=" * 62)
    print("SELF-TEST PASSED")
    print("=" * 62)


# =============================================================================
def main():
    ap = argparse.ArgumentParser(
        description="BatchNorm recalibration baseline against per-column "
                    "loading-gain calibration.")
    ap.add_argument("--sweep", default="32,64,128,256")
    ap.add_argument("--ckpt-pattern", default="qat_b{B}.pth")
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--dataset", default="cifar10")
    ap.add_argument("--num-classes", type=int, default=10)
    ap.add_argument("--max-images", type=int, default=0,
                    help="0 = full test set")
    ap.add_argument("--calib-images", type=int, default=2000,
                    help="Train-split images used to re-estimate BN statistics.")
    ap.add_argument("--calib-batches", type=int, default=0,
                    help="Cap on calibration batches; 0 = all.")
    ap.add_argument("--batch-size", type=int, default=128,
                    help="Must match analog_eval.py (128): the ADC full-scale fit "
                         "depends slightly on how calibration images are batched.")
    ap.add_argument("--tile-k", type=int, default=16)
    ap.add_argument("--r-sense", type=float, default=20.0)
    ap.add_argument("--vread", type=float, default=0.1)
    ap.add_argument("--scale-mode", default="e8m0")
    ap.add_argument("--adc-bits", type=int, default=6)
    ap.add_argument("--adc-fs-mode", default="calibrated",
                    choices=["calibrated", "oracle"],
                    help="ADC full scale: fitted on training images and frozen "
                         "(default), or the peak of the current test batch "
                         "('oracle', the behaviour before 2026-11-23).")
    ap.add_argument("--adc-fs-calib-images", type=int, default=512)
    ap.add_argument("--adc-fs-headroom", type=float, default=1.0)
    ap.add_argument("--adc-fs-granularity", default="tile",
                    choices=["tile", "layer"])
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--no-skip-first-last", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-csv", default=None)
    ap.add_argument("--self-test", action="store_true")
    # Readout, device point and wires: the same flags as analog_eval.py, so
    # both scripts model the same chip (--sense, --r-scale, --r-access,
    # --r-wl, --r-drv, --r-bl, --wire-correction, --wire-workers, --wire-cache).
    ae.add_device_args(ap)
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    ae.configure_from_args(args)
    device = torch.device(args.device or
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"device: {device}   dataset: {args.dataset}")

    rows = []
    for b in [int(x) for x in args.sweep.split(",")]:
        ckpt = args.ckpt_pattern.format(B=b)
        print(f"\n=== B={b}, checkpoint {ckpt} ===", flush=True)
        r = compare(ckpt, b, args, device)
        rows.append(r)
        print(f"  ideal {r['ideal']:.2f}%   raw {r['raw']:.2f}%   "
              f"BN-recal {r['bn']:.2f}%   per-column {r['corrected']:.2f}%")

    print("\n" + "=" * 84)
    print("BN RECALIBRATION vs PER-COLUMN LOADING-GAIN CALIBRATION")
    print("=" * 84)
    print(f"{'B=M':>5}{'ideal':>9}{'raw':>9}{'BN-recal':>11}{'per-col':>10}"
          f"{'BN gap':>10}{'per-col gap':>14}")
    print("-" * 84)
    for r in rows:
        print(f"{r['block_size']:>5}{r['ideal']:>9.2f}{r['raw']:>9.2f}"
              f"{r['bn']:>11.2f}{r['corrected']:>10.2f}"
              f"{-r['bn_gap']:>+10.2f}{-r['corrected_gap']:>+14.2f}")
    print("-" * 84)

    # Derived from the data rather than asserted: a hardcoded conclusion
    # survives a change of sign in the numbers beneath it.
    worst_bn = max(r["bn_gap"] for r in rows)
    worst_col = max(r["corrected_gap"] for r in rows)
    print(f"Worst gap to ceiling:  BN recalibration {worst_bn:.2f} pts, "
          f"per-column {worst_col:.2f} pts.")

    tall = [r for r in rows if r["block_size"] >= 128]
    short = [r for r in rows if r["block_size"] < 128]
    if tall and short:
        gs = sum(r["bn_gap"] for r in short) / len(short)
        gt = sum(r["bn_gap"] for r in tall) / len(tall)
        print(f"BN gap averages {gs:.2f} pts at B<128 and {gt:.2f} pts at "
              f"B>=128.")
        if gt > gs + 0.5:
            print("BN recalibration degrades with tile height, as predicted: a")
            print("per-channel scalar cannot represent per-column variation in")
            print("G_col, and that variation grows with M. The per-column")
            print("correction is exact and flat in M. The distinction holds.")
        else:
            print("BN recalibration does NOT degrade appreciably with tile")
            print("height. The 'per-layer cannot capture per-column' argument")
            print("is not supported by this data and must be dropped. What")
            print("survives is exactness, freedom from calibration data, and")
            print("applicability to networks without BatchNorm.")

    if args.out_csv and rows:
        with open(args.out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nWrote {args.out_csv}")


if __name__ == "__main__":
    main()
