#!/usr/bin/env python3
"""    python3 eval_fp32.py --checkpoint python/resnet18_cifar10_fp32.pth         --data-dir ~/cifar_data"""
import argparse
import time

import torch

import analog_eval as ae


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="python/resnet18_cifar10_fp32.pth")
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--dataset", default="cifar10")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    n_cls = ae.DATASETS[args.dataset][3]
    loader, n = ae.cifar_loader(args.data_dir, args.max_images, args.batch_size,
                                args.dataset)
    m = ae.build_model(args.checkpoint, n_cls, device)
    t0 = time.time()
    acc = ae.top1(m, loader, device)
    print(f"FP32 {args.checkpoint}: {acc:.2f}% on {n} test images ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
