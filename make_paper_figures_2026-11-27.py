#!/usr/bin/env python3
"""Inputs (all under --results unless noted):
    json/hw_fu_b{M}_a4.json            hw_model.py, 4-bit codes
    csv/w5_eval_s{0,1,2}.csv           run_w5_2026-11-24.sh
    csv/w5_qat_b{M}_s{S}.csv           run_w5_2026-11-24.sh
    csv/ov_w6_b{M}.csv                 run_overnight_2026-11-24.sh (8-bit codes)
    csv/ov_acc_alpha8.csv              sigma = 0 point of fig8 (8-bit codes)

    python3 make_paper_figures_2026-11-27.py --outdir ../FP2_ReRAM_CNN_Paper
    python3 make_paper_figures_2026-11-27.py --self-test"""
import argparse
import csv
import glob
import json
import os
import shutil
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

MS = [32, 64, 128, 256]
SEEDS = [0, 1, 2]

# Categorical slots in fixed order (validated: CVD dE >= 11.8 adjacent).
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
GREY = "#9c9c9c"
INK, INK2 = "#191919", "#666666"
MARK = {32: "o", 64: "s", 128: "^", 256: "D"}
COL = {32: C1, 64: C2, 128: C3, 256: C4}

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.5, "lines.markersize": 4.5, "savefig.dpi": 300,
    "pdf.fonttype": 42, "font.family": "serif",
})


# --- helpers --------------------------------------------------------------
def read_csv(path):
    with open(path, newline="") as f:
        return [{k: _num(v) for k, v in r.items()} for r in csv.DictReader(f)]


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def save(fig, outdir, name, backup):
    for ext in ("png", "pdf"):
        p = os.path.join(outdir, f"{name}.{ext}")
        if os.path.exists(p) and backup:
            os.makedirs(backup, exist_ok=True)
            shutil.copy2(p, os.path.join(backup, f"{name}.{ext}"))
        fig.savefig(p, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"  wrote {os.path.join(outdir, name)}.png / .pdf")


def ms_axis(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks(MS)
    ax.set_xticklabels([str(m) for m in MS])
    ax.minorticks_off()
    ax.set_xlabel("tile height $M$ $(=B)$")


def w5_eval(results):
    rows = []
    for s in SEEDS:
        p = os.path.join(results, "csv", f"w5_eval_s{s}.csv")
        if os.path.exists(p):
            rows += read_csv(p)
    out = {}
    for m in MS:
        r = [x for x in rows if int(x["block_size"]) == m]
        if not r:
            continue
        out[m] = {k: (float(np.mean([x[k] for x in r])),
                      float(np.std([x[k] for x in r], ddof=1 if len(r) > 1 else 0)), len(r))
                  for k in ("acc_ideal", "acc_analog", "acc_corrected")}
    return out


def hw(results):
    out = {}
    for m in MS:
        p = os.path.join(results, "json", f"hw_fu_b{m}_a4.json")
        if os.path.exists(p):
            out[m] = json.load(open(p))["result"]
    return out


# --- figures --------------------------------------------------------------
def fig_reram_states(outdir, backup, r_lrs, r_mid, r_hrs):
    def fmt(r):
        return (f"{r/1e6:.1f} M$\\Omega$" if r >= 1e6 else f"{r/1e3:.1f} k$\\Omega$"
                if r < 1e5 else f"{r/1e3:.0f} k$\\Omega$")
    fig, axes = plt.subplots(1, 3, figsize=(3.5, 1.55))
    rng = np.random.default_rng(3)
    spec = [("HRS", "no filament", r_hrs, 0.0),
            ("MID", "partial filament", r_mid, 0.55),
            ("LRS", "full filament", r_lrs, 1.0)]
    for ax, (name, sub, r, frac) in zip(axes, spec):
        ax.set_xlim(0, 1); ax.set_ylim(-0.62, 1.0); ax.axis("off")
        ax.add_patch(Rectangle((0.08, 0.78), 0.84, 0.14, color="#b0b0b0", lw=0))
        ax.add_patch(Rectangle((0.08, 0.14), 0.84, 0.64, color="#e3e3fa", lw=0))
        ax.add_patch(Rectangle((0.08, 0.0), 0.84, 0.14, color="#b0b0b0", lw=0))
        ax.text(0.5, 0.85, "top electrode", ha="center", va="center", fontsize=5.5)
        ax.text(0.5, 0.07, "bottom electrode", ha="center", va="center", fontsize=5.5)
        # scattered vacancies
        for _ in range(6):
            ax.plot(rng.uniform(0.15, 0.85), rng.uniform(0.2, 0.72), "o",
                    color="#b5502a", ms=2.2)
        # filament grows from the bottom electrode
        if frac > 0:
            ys = np.linspace(0.17, 0.17 + 0.58 * frac, max(2, int(8 * frac)))
            ax.plot([0.5] * len(ys), ys, "o", color="#b5502a", ms=3.0)
        ax.text(0.5, -0.17, name, ha="center", va="center", fontsize=8,
                fontweight="bold")
        ax.text(0.5, -0.36, f"$R\\approx${fmt(r)}", ha="center", va="center",
                fontsize=7)
        ax.text(0.5, -0.54, sub, ha="center", va="center", fontsize=6,
                color=INK2)
    save(fig, outdir, "ReRAM_States", backup)


def retention_stats(ckpts, r_sense, tile_k, r_scale):
    """1/alpha_j over every bitline of every analog layer, for each M."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import torch
    import torch.nn as nn
    import analog_eval as ae
    ae.configure(r_scale, 0.0, "single")          # float alpha, no wires
    dev = torch.device("cpu")
    out = {}
    for m, paths in ckpts.items():
        vals = []
        for p in paths:
            model = ae.build_model(p, 10, dev)
            convs = [mod for _, mod in model.named_modules()
                     if isinstance(mod, nn.Conv2d)][1:]   # stem stays digital
            for c in convs:
                layer = ae.AnalogConv2d(c, m, tile_k, r_sense, 0.1, "e8m0", dev,
                                        mode="corrected", dtype=torch.float64)
                vals.append((1.0 / layer.corr_s).reshape(-1).numpy())
        v = np.concatenate(vals)
        out[m] = dict(mean=float(v.mean()), p5=float(np.percentile(v, 5)),
                      p95=float(np.percentile(v, 95)), n=int(v.size),
                      nets=len(paths))
    return out


def fig_attenuation(outdir, backup, ret, ev):
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.5, 1.75))
    if ret:
        ms = [m for m in MS if m in ret]
        mean = np.array([100 * ret[m]["mean"] for m in ms])
        lo = mean - np.array([100 * ret[m]["p5"] for m in ms])
        hi = np.array([100 * ret[m]["p95"] for m in ms]) - mean
        a.errorbar(ms, mean, yerr=[lo, hi], fmt="o-", color=C1, capsize=2,
                   elinewidth=0.8)
        for m, y in zip(ms, mean):
            a.annotate(f"{y:.0f}%", (m, y), xytext=(4, 4),
                       textcoords="offset points", fontsize=6.5)
    a.set_ylim(0, 100)
    a.set_ylabel("current reaching\nsense node (%)")
    a.set_title("(a) $1/(1+R_sG_{\\mathrm{col}})$ per bitline")
    ms_axis(a)
    ms = [m for m in MS if m in ev]
    for key, lab, col, mk, ls in (("acc_corrected", "calibrated", C3, "^", "-"),
                                  ("acc_analog", "raw", C2, "s", "--")):
        y = [ev[m][key][0] for m in ms]
        e = [ev[m][key][1] for m in ms]
        b.errorbar(ms, y, yerr=e, fmt=mk + ls, color=col, capsize=2,
                   elinewidth=0.8, label=lab)
    b.set_ylim(0, 100)
    b.set_ylabel("CIFAR-10 top-1 (%)")
    b.set_title("(b) accuracy, 3 seeds")
    ms_axis(b)
    b.legend(loc="lower left", frameon=False)
    fig.tight_layout(w_pad=0.8)
    save(fig, outdir, "fig2_loading_attenuation", backup)


def fig_energy(outdir, backup, H):
    ms = [m for m in MS if m in H]
    parts = {"ADC": [], "wordline drivers": [], "correction multiply": [],
             "array + accumulation": []}
    pj = []
    for m in ms:
        L = H[m]["per_layer"]
        e = np.array([l["energy_nj"] for l in L])
        w = e / e.sum()
        adc = float((w * [l["adc_energy_frac"] for l in L]).sum())
        drv = float((w * [l["dac_energy_frac"] for l in L]).sum())
        mul = float((w * [l["mult_energy_frac"] for l in L]).sum())
        for k, v in zip(parts, (adc, drv, mul, 1 - adc - drv - mul)):
            parts[k].append(100 * v)
        pj.append(H[m]["pj_per_mac"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.5, 2.05),
                               gridspec_kw={"width_ratios": [1.15, 1]})
    x = np.arange(len(ms))
    bottom = np.zeros(len(ms))
    for (k, v), col in zip(parts.items(), (C1, C2, C3, GREY)):
        a.bar(x, v, 0.68, bottom=bottom, color=col, label=k,
              edgecolor="white", linewidth=0.8)
        for xi, yi, bi in zip(x, v, bottom):
            if yi >= 6:
                a.text(xi, bi + yi / 2, f"{yi:.0f}", ha="center", va="center",
                       fontsize=6, color="white" if col == C1 else INK)
        bottom += np.array(v)
    a.set_xticks(x); a.set_xticklabels([str(m) for m in ms])
    a.set_xlabel("tile height $M$ $(=B)$")
    a.set_ylabel("share of tile energy (%)")
    a.set_ylim(0, 100); a.grid(axis="x", visible=False)
    h, l = a.get_legend_handles_labels()
    b.plot(x, pj, "o-", color=C1)
    for xi, y in zip(x, pj):
        b.annotate(f"{y:.4f}", (xi, y), xytext=(0, 5), textcoords="offset points",
                   fontsize=6, ha="center")
    b.set_xticks(x); b.set_xticklabels([str(m) for m in ms])
    b.set_xlabel("tile height $M$ $(=B)$")
    b.set_xlim(-0.5, len(ms) - 0.5)
    b.set_ylabel("energy per MAC (pJ)")
    b.set_ylim(0, max(pj) * 1.3)
    fig.tight_layout(w_pad=0.8, rect=(0, 0, 1, 0.86))
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=5.8,
               handlelength=0.9, columnspacing=0.7, handletextpad=0.4,
               bbox_to_anchor=(0.5, 1.0))
    save(fig, outdir, "fig3_energy_breakdown", backup)
    return parts, pj


def fig_pareto(outdir, backup, H, ev):
    ms = [m for m in MS if m in H and m in ev]
    tw = [H[m]["tops_per_w"] for m in ms]
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    ax.plot(tw, [ev[m]["acc_ideal"][0] for m in ms], ":", color=GREY,
            label="FP2 digital ceiling")
    ax.errorbar(tw, [ev[m]["acc_corrected"][0] for m in ms],
                yerr=[ev[m]["acc_corrected"][1] for m in ms], fmt="^-",
                color=C3, capsize=2, elinewidth=0.8, label="calibrated")
    ax.errorbar(tw, [ev[m]["acc_analog"][0] for m in ms],
                yerr=[ev[m]["acc_analog"][1] for m in ms], fmt="s--",
                color=C2, capsize=2, elinewidth=0.8, label="raw")
    for m, x in zip(ms, tw):
        ax.annotate(f"$M$={m}", (x, ev[m]["acc_analog"][0]), xytext=(4, 4),
                    textcoords="offset points", fontsize=6.5)
        ax.annotate(f"{x:.0f}", (x, ev[m]["acc_corrected"][0]), xytext=(0, 6),
                    textcoords="offset points", fontsize=6, ha="center",
                    color=INK2)
    ax.set_xlabel("simulated tile-level efficiency (TOPS/W)")
    ax.set_ylabel("CIFAR-10 top-1 (%)")
    ax.set_ylim(0, 100)
    ax.set_xlim(0, max(tw) * 1.12)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.62), frameon=False,
              fontsize=6.5)
    fig.tight_layout()
    save(fig, outdir, "fig4_pareto", backup)


def fig_qat(outdir, backup, results):
    hist = {}
    for m in MS:
        runs = []
        for s in SEEDS:
            p = os.path.join(results, "csv", f"w5_qat_b{m}_s{s}.csv")
            if os.path.exists(p):
                runs.append(read_csv(p))
        if runs:
            hist[m] = runs
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.5, 1.8))
    for m, runs in hist.items():
        ep = np.array([r["epoch"] for r in runs[0]])
        acc = np.array([[r["test_acc"] for r in run] for run in runs])
        mu, sd = acc.mean(0), acc.std(0, ddof=1 if len(acc) > 1 else 0)
        a.plot(ep, mu, MARK[m] + "-", color=COL[m], label=f"$B$={m}", ms=3)
        a.fill_between(ep, mu - sd, mu + sd, color=COL[m], alpha=0.15, lw=0)
        util = np.array([[r["cell_utilization_pct"] for r in run] for run in runs]).mean(0)
        b.plot(ep, util, MARK[m] + "-", color=COL[m], ms=3)
        b.annotate(f"$B$={m}", (ep[-1], util[-1]), xytext=(3, 0),
                   textcoords="offset points", fontsize=6, va="center")
    a.set_xlabel("QAT epoch"); a.set_ylabel("test top-1 (%)")
    a.set_title("(a) accuracy, mean $\\pm$ std")
    a.legend(loc="lower right", frameon=False, ncol=2, fontsize=6,
             handlelength=1.2, columnspacing=0.6)
    b.set_xlabel("QAT epoch"); b.set_ylabel("non-zero weights (%)")
    b.set_title("(b) cell utilization")
    b.set_xlim(right=b.get_xlim()[1] + 2.5)
    for ax in (a, b):
        ax.set_xticks([1, 4, 7, 10])
    fig.tight_layout(w_pad=0.8)
    save(fig, outdir, "fig6_qat_history", backup)
    return hist


def fig_variability(outdir, backup, results):
    s0 = {int(r["block_size"]): r["acc_corrected"]
          for r in read_csv(os.path.join(results, "csv", "ov_acc_alpha8.csv"))}
    fig, axes = plt.subplots(1, 4, figsize=(3.5, 1.65), sharey=True)
    lo = 100
    for ax, m in zip(axes, MS):
        rows = read_csv(os.path.join(results, "csv", f"ov_w6_b{m}.csv"))
        sig = [0.0] + [100 * r["sigma"] for r in rows]
        for key, lab, col, fmt in (("blind", "blind", C1, "o-"),
                                   ("measured", "Measured-$\\alpha$", C2, "^--")):
            y = [s0[m]] + [r[key] for r in rows]
            e = [0.0] + [r[key + "_sd"] for r in rows]
            ax.errorbar(sig, y, yerr=e, fmt=fmt, color=col, capsize=1.5,
                        elinewidth=0.7, ms=3, label=lab)
            lo = min(lo, min(np.array(y) - np.array(e)))
        ax.set_title(f"$M$={m}")
        ax.set_xticks([0, 10, 20])
        ax.set_xlabel("$\\sigma_{dev}$ (%)")
    axes[0].set_ylabel("CIFAR-10 top-1 (%)")
    axes[0].set_ylim(np.floor(lo * 2) / 2 - 0.5, 93.0)
    axes[0].legend(loc="lower left", frameon=False, fontsize=5.5,
                   handlelength=1.3, borderaxespad=0.2)
    fig.tight_layout(w_pad=0.3)
    save(fig, outdir, "fig8_variability", backup)


# --- driver ---------------------------------------------------------------
def find_ckpts(ckpt_dir):
    out = {}
    for m in MS:
        p = sorted(glob.glob(os.path.join(ckpt_dir, f"qat_b{m}_s[0-9].pth")))
        if not p and os.path.exists(os.path.join(ckpt_dir, f"qat_b{m}.pth")):
            p = [os.path.join(ckpt_dir, f"qat_b{m}.pth")]
        if p:
            out[m] = p
    return out


def run(args):
    os.makedirs(args.outdir, exist_ok=True)
    backup = os.path.join(args.outdir, "backup_figs_2026-11-27")
    r_lrs, r_mid, r_hrs = 54280.0, 109980.0, 21858720.0
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import analog_eval as ae
        ae.configure(args.r_scale, 0.0, "single")
        r_lrs, r_mid, r_hrs = ae.R_LRS, ae.R_MID, ae.R_HRS
    except Exception as e:                      # figure still drawable
        print(f"  (analog_eval not importable: {e}; using locked values)")
    print("ReRAM_States")
    fig_reram_states(args.outdir, backup, r_lrs, r_mid, r_hrs)

    ev = w5_eval(args.results)
    H = hw(args.results)
    ret = {}
    if not args.skip_retention:
        ck = find_ckpts(args.ckpt_dir)
        if ck:
            print("fig2: computing 1/alpha over the deployed networks "
                  f"({sum(len(v) for v in ck.values())} checkpoints)...")
            ret = retention_stats(ck, args.r_sense, args.tile_k, args.r_scale)
        else:
            print(f"  no checkpoints in {args.ckpt_dir}; fig2(a) left empty")
    fig_attenuation(args.outdir, backup, ret, ev)
    print("fig3"); parts, pj = fig_energy(args.outdir, backup, H)
    print("fig4"); fig_pareto(args.outdir, backup, H, ev)
    print("fig6"); fig_qat(args.outdir, backup, args.results)
    print("fig8"); fig_variability(args.outdir, backup, args.results)

    print("\nNUMBERS FOR THE TEXT")
    if ret:
        for m in MS:
            if m in ret:
                r = ret[m]
                print(f"  fig2  M={m:>3}: mean {100*r['mean']:.1f}% of the ideal current "
                      f"reaches the sense node (5-95%: {100*r['p5']:.1f}-{100*r['p95']:.1f}%), "
                      f"{r['n']} bitlines, {r['nets']} network(s)")
    for i, m in enumerate([m for m in MS if m in H]):
        print(f"  fig3  M={m:>3}: ADC {parts['ADC'][i]:.1f}%  drivers "
              f"{parts['wordline drivers'][i]:.1f}%  multiply "
              f"{parts['correction multiply'][i]:.1f}%  rest "
              f"{parts['array + accumulation'][i]:.1f}%  {pj[i]:.4f} pJ/MAC")
    for m in MS:
        if m in ev and m in H:
            print(f"  fig4  M={m:>3}: {H[m]['tops_per_w']:.1f} TOPS/W  raw "
                  f"{ev[m]['acc_analog'][0]:.2f}+/-{ev[m]['acc_analog'][1]:.2f}  "
                  f"calibrated {ev[m]['acc_corrected'][0]:.2f}+/-"
                  f"{ev[m]['acc_corrected'][1]:.2f}  ceiling {ev[m]['acc_ideal'][0]:.2f}")
    print(f"\nFigures in {os.path.abspath(args.outdir)}; previous versions in "
          f"{os.path.abspath(backup)}")


def self_test():
    """Synthetic results + a random ResNet-18 checkpoint; checks every figure
    is written and the energy shares add up to 100 %."""
    import tempfile
    tmp = tempfile.mkdtemp()
    res = os.path.join(tmp, "results"); os.makedirs(os.path.join(res, "csv"))
    os.makedirs(os.path.join(res, "json"))
    for s in SEEDS:
        with open(os.path.join(res, "csv", f"w5_eval_s{s}.csv"), "w") as f:
            f.write("block_size,acc_ideal,acc_analog,acc_corrected\n")
            for m, raw in zip(MS, (82, 57, 24, 12)):
                f.write(f"{m},{92.3+0.05*s},{raw+s},{92.0+0.1*s}\n")
    for m in MS:
        for s in SEEDS:
            with open(os.path.join(res, "csv", f"w5_qat_b{m}_s{s}.csv"), "w") as f:
                f.write("epoch,test_acc,cell_utilization_pct,quant_residual_pct\n")
                for e in range(1, 11):
                    f.write(f"{e},{90+0.25*e+0.1*s},{40-m/32},{50+m/32}\n")
        with open(os.path.join(res, "csv", f"ov_w6_b{m}.csv"), "w") as f:
            f.write("block_size,sigma,n_seeds,blind,blind_sd,measured,measured_sd\n")
            for i, sg in enumerate((0.05, 0.1, 0.15, 0.2)):
                f.write(f"{m},{sg},5,{92-0.3*i},0.1,{92-0.3*i-0.02},0.12\n")
        L = [dict(energy_nj=e, adc_energy_frac=a, dac_energy_frac=d,
                  mult_energy_frac=u) for e, a, d, u in
             ((100, 0.6, 0.3, 0.07), (300, 0.5, 0.4, 0.06))]
        json.dump({"result": {"per_layer": L, "pj_per_mac": 0.05 * 32 / m,
                              "tops_per_w": 38 * m / 32}},
                  open(os.path.join(res, "json", f"hw_fu_b{m}_a4.json"), "w"))
    with open(os.path.join(res, "csv", "ov_acc_alpha8.csv"), "w") as f:
        f.write("block_size,acc_corrected\n" + "".join(f"{m},92.1\n" for m in MS))
    ck = os.path.join(tmp, "python"); os.makedirs(ck)
    have_torch = True
    try:
        import torch, torchvision
        net = torchvision.models.resnet18(weights=None, num_classes=10)
        net.conv1 = torch.nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        net.maxpool = torch.nn.Identity()
        for m in (32, 128):
            torch.save(net.state_dict(), os.path.join(ck, f"qat_b{m}.pth"))
    except Exception:
        have_torch = False
    out = os.path.join(tmp, "out")
    ns = argparse.Namespace(outdir=out, results=res, ckpt_dir=ck, r_sense=835.0,
                            tile_k=16, r_scale=100.0,
                            skip_retention=not have_torch)
    run(ns)
    names = ["ReRAM_States", "fig2_loading_attenuation", "fig3_energy_breakdown",
             "fig4_pareto", "fig6_qat_history", "fig8_variability"]
    ok = all(os.path.exists(os.path.join(out, f"{n}.{e}"))
             for n in names for e in ("png", "pdf"))
    H = hw(res)
    e = np.array([l["energy_nj"] for l in H[32]["per_layer"]])
    share = sum((e / e.sum() * [l[k] for l in H[32]["per_layer"]]).sum()
                for k in ("adc_energy_frac", "dac_energy_frac", "mult_energy_frac"))
    ok &= 0 < share < 1
    print("\nSELF-TEST " + ("PASSED" if ok else "FAILED")
          + ("" if have_torch else " (no torch: fig2(a) skipped)"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default="../FP2_ReRAM_CNN_Paper")
    ap.add_argument("--results", default="results")
    ap.add_argument("--ckpt-dir", default="python")
    ap.add_argument("--r-sense", type=float, default=835.0)
    ap.add_argument("--r-scale", type=float, default=100.0)
    ap.add_argument("--tile-k", type=int, default=16)
    ap.add_argument("--skip-retention", action="store_true",
                    help="Do not load checkpoints (fig2(a) left empty).")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
