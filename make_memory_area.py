#!/usr/bin/env python3
"""make_memory_area.py
Weight-array silicon footprint for one network held fully resident, across
three storage technologies.

Usage
    python3 make_memory_area.py --outdir paper/figures"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C_RERAM = "#1f77b4"
C_SRAM = "#d62728"
C_SRAM2 = "#ff7f0e"

CELL_F2_RERAM = 40.0
CELL_F2_SRAM = 140.0
F_NM = 65.0


def um2_per_f2(f_nm=F_NM):
    f = f_nm / 1000.0
    return f * f


SCALE_BITS = 8          # one E8M0 shared scale per block
ALPHA_BITS = 4          # one 4-bit correction code per bitline (ReRAM design only)


def areas(n_weights, sram_block=32, cim_block=128):
    """Every design pays for its block scales.

    sram_block: block size of the digital FP2 baseline (32 per the FP2 spec,
                so 2 + 8/32 = 2.25 bits/weight).
    cim_block:  block size of the ReRAM design (B = M = 128 in the headline).
                Its scales live in SRAM next to the crossbar."""
    a = um2_per_f2()
    mm2 = lambda cells, f2: cells * f2 * a * 1e-6
    # The ReRAM design also stores one correction code per bitline, i.e. per
    # block of cim_block weights, in the same SRAM as the scale.
    scales_cim = n_weights * (SCALE_BITS + ALPHA_BITS) / cim_block
    return {
        # FP32 in SRAM: 32 bits per weight.
        "SRAM, FP32": (mm2(n_weights * 32, CELL_F2_SRAM), C_SRAM),
        # FP2 in SRAM: 2 bits per weight plus the shared scale.
        "SRAM, FP2": (mm2(n_weights * (2 + SCALE_BITS / sram_block),
                          CELL_F2_SRAM), C_SRAM2),
        # 2T2R: two cells per weight, one per polarity, plus SRAM scales.
        "ReRAM 2T2R, FP2": (mm2(n_weights * 2, CELL_F2_RERAM)
                            + mm2(scales_cim, CELL_F2_SRAM), C_RERAM),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=int, default=11_157_504)
    ap.add_argument("--outdir", default="paper/figures")
    ap.add_argument("--sram-block", type=int, default=32,
                    help="Block size of the FP2 SRAM baseline (FP2 spec: 32).")
    ap.add_argument("--cim-block", type=int, default=128,
                    help="Block size of the ReRAM design (headline: B = M = 128).")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    A = areas(args.weights, args.sram_block, args.cim_block)

    if args.self_test:
        r = A["ReRAM 2T2R, FP2"][0]
        print(f"  ReRAM 2T2R FP2   {r:8.2f} mm2")
        print(f"  SRAM FP2         {A['SRAM, FP2'][0]:8.2f} mm2  "
              f"({A['SRAM, FP2'][0]/r:.2f}x)")
        print(f"  SRAM FP32        {A['SRAM, FP32'][0]:8.2f} mm2  "
              f"({A['SRAM, FP32'][0]/r:.2f}x)")
        if (args.sram_block, args.cim_block) == (32, 128):
            # 3.77 mm2 of cells + 0.62 mm2 of SRAM (8-bit scale + 4-bit
            # correction code per 128 weights)
            assert abs(r - 4.39) < 0.02, r
            assert abs(A["SRAM, FP2"][0] - 14.85) < 0.05      # 2.25 bit/weight
        assert abs(A["SRAM, FP32"][0] - 211.20) < 0.5
        print("  SELF-TEST PASSED")
        return

    os.makedirs(args.outdir, exist_ok=True)
    labels = list(A.keys())[::-1]
    vals = [A[k][0] for k in labels]
    cols = [A[k][1] for k in labels]

    fig, ax = plt.subplots(figsize=(5.4, 2.6))
    bars = ax.barh(labels, vals, color=cols, height=0.6)
    ax.set_xscale("log")
    ax.set_xlim(1, vals[-1] * 4 if vals[-1] > max(vals) else max(vals) * 4)
    ax.set_xlabel("weight-array active area (mm$^2$, 65 nm, log scale)")

    base = A["ReRAM 2T2R, FP2"][0]
    for b, v in zip(bars, vals):
        txt = f"{v:.2f} mm$^2$" + ("" if abs(v - base) < 1e-9
                                   else f"   ({v/base:.1f}$\\times$)")
        ax.text(v * 1.12, b.get_y() + b.get_height() / 2, txt,
                va="center", fontsize=8)

    ax.set_title(f"{args.weights/1e6:.2f} M weights held resident",
                 fontsize=9, pad=6)
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.outdir, f"fig9_memory_area.{ext}"))
    plt.close(fig)
    print(f"  wrote fig9_memory_area.pdf / .png to {args.outdir}")


if __name__ == "__main__":
    main()
