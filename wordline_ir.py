#!/usr/bin/env python3
"""wordline_ir.py
Quantifies wordline IR drop and tests whether it can be calibrated away.

Setting R_WL = R_DRV = R_BL = 0 must reproduce the shared-Rsense formula the
rest of the project uses; --self-test asserts exactly that, which is what makes
this script trustworthy as a check on the main model.

Usage:
    python3 wordline_ir.py --self-test

    # how big is the effect, and does a per-row constant remove it?
    python3 wordline_ir.py --sweep-m 32,64,128,256 --r-wl 0.5 --r-drv 50

    # the sensitivity that matters: error against wire resistance
    python3 wordline_ir.py --sweep-rwl 0,0.1,0.25,0.5,1.0,2.0 --tile-m 128"""
import argparse
import sys

import numpy as np

try:
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    SCIPY = True
except ImportError:
    SCIPY = False

R_LRS, R_MID, R_HRS = 542.8, 1099.8, 218587.2
R_SENSE_DEFAULT, VREAD_DEFAULT = 20.0, 0.1
# Series resistance per cell, e.g. the on-resistance of the 2T2R access
# transistor. A linear stand-in: it captures how a series element compresses
# the levels, not the transistor's own nonlinearity. Set by --r-access.
R_ACCESS = 0.0


def set_device(r_lrs=None, r_mid=None, r_hrs=None, r_scale=1.0, r_access=0.0):
    """Override the device levels for this run. r_scale multiplies all three
    resistances, so the LRS/HRS contrast stays at 403 while R_LRS moves."""
    global R_LRS, R_MID, R_HRS, R_ACCESS
    R_LRS = (r_lrs if r_lrs is not None else 542.8) * r_scale
    R_MID = (r_mid if r_mid is not None else 1099.8) * r_scale
    R_HRS = (r_hrs if r_hrs is not None else 218587.2) * r_scale
    R_ACCESS = r_access


def level_ratio():
    """Effective (MID - HRS) / (LRS - HRS) with the series resistance
    included. FP2 needs 0.5; a series element pushes it toward 1."""
    g = lambda r: 1.0 / (r + R_ACCESS)
    return (g(R_MID) - g(R_HRS)) / (g(R_LRS) - g(R_HRS))


# =============================================================================
def fp2_conductances(levels):
    """FP2 levels -> (Gp, Gn), matching analog_eval.fp2_resistances."""
    mag = np.abs(levels)
    r_mag = np.where(mag > 0.75, R_LRS, np.where(mag > 0.25, R_MID, R_HRS))
    pos = levels >= 0
    Rp = np.where(pos, r_mag, R_HRS)
    Rn = np.where(pos, R_HRS, r_mag)
    # The access resistance is in series with every cell, so the cell is
    # replaced by one conductance 1/(R + R_ACCESS).
    return 1.0 / (Rp + R_ACCESS), 1.0 / (Rn + R_ACCESS)


def solve_ideal(G, V, r_sense, vread):
    """Ideal MAC: no loading of any kind. The reference."""
    return G.T @ (vread * V)


def solve_bitline_only(G, V, r_sense, vread):
    """Shared-Rsense loading, ideal wordline. The model used everywhere else."""
    Vw = vread * V
    num = G.T @ Vw
    den = G.sum(0) + 1.0 / r_sense
    return (num / den[:, None]) / r_sense


def solve_mesh(G, V, r_sense, vread, r_wl, r_drv, r_bl):
    """Full 2-D mesh solve.

    Node ordering: wordline node (i,k) -> i*K + k
                   bitline  node (i,k) -> M*K + i*K + k

    Returns the current delivered into each bitline's sense resistor, shape
    [K, P] for P activation vectors."""
    if not SCIPY:
        raise SystemExit("scipy required for the mesh solve: "
                         "pip install scipy --break-system-packages")
    M, K = G.shape
    P = V.shape[1]
    N = 2 * M * K

    def wl(i, k):
        return i * K + k

    def bl(i, k):
        return M * K + i * K + k

    rows, cols, vals = [], [], []

    def add(r, c, v):
        rows.append(r); cols.append(c); vals.append(v)

    # Guard the ideal-wire limit. Driving r->0 with a huge conductance wrecks
    # the conditioning of the matrix (cell conductances are ~1e-3 S, so 1e12 S
    # wire gives a condition number ~1e15 and the LU solve loses all precision).
    # 1e-6 ohm is already 1e-9 of the cell resistance and solves cleanly.
    IDEAL_WIRE = 1e-6
    r_wl = max(r_wl, IDEAL_WIRE)
    r_drv = max(r_drv, IDEAL_WIRE)
    r_bl = max(r_bl, IDEAL_WIRE)

    g_wl = 1.0 / r_wl if r_wl > 0 else None
    g_bl = 1.0 / r_bl if r_bl > 0 else None
    g_drv = 1.0 / r_drv if r_drv > 0 else None

    # Cell conductances couple the two planes at every crosspoint.
    for i in range(M):
        for k in range(K):
            a, b = wl(i, k), bl(i, k)
            g = G[i, k]
            add(a, a, g); add(a, b, -g)
            add(b, b, g); add(b, a, -g)

    # Wordline series resistors: node (i,k) to (i,k+1).
    for i in range(M):
        for k in range(K - 1):
            a, b = wl(i, k), wl(i, k + 1)
            add(a, a, g_wl); add(a, b, -g_wl)
            add(b, b, g_wl); add(b, a, -g_wl)
        add(wl(i, 0), wl(i, 0), g_drv)          # to the driver source

    # Bitline series resistors: node (i,k) to (i+1,k), last row into R_SENSE.
    for k in range(K):
        for i in range(M - 1):
            a, b = bl(i, k), bl(i + 1, k)
            add(a, a, g_bl); add(a, b, -g_bl)
            add(b, b, g_bl); add(b, a, -g_bl)
        add(bl(M - 1, k), bl(M - 1, k), 1.0 / r_sense)   # to ground

    A = sp.csc_matrix(sp.coo_matrix((vals, (rows, cols)), shape=(N, N)))
    lu = spla.splu(A)

    out = np.zeros((K, P))
    for p in range(P):
        rhs = np.zeros(N)
        for i in range(M):
            rhs[wl(i, 0)] = g_drv * vread * V[i, p]
        x = lu.solve(rhs)
        for k in range(K):
            out[k, p] = x[bl(M - 1, k)] / r_sense
    return out


# =============================================================================
def make_tile(M, K, P, rng, sparsity=0.5):
    """Random FP2 tile and post-ReLU-like activations."""
    levels = rng.choice([-1.0, -0.5, 0.0, 0.5, 1.0], size=(M, K))
    V = rng.random((M, P))
    V[rng.random((M, P)) < sparsity] = 0.0        # post-ReLU sparsity
    return levels, V


def relerr(a, b):
    d = np.abs(b).sum()
    return 100.0 * np.abs(a - b).sum() / max(d, 1e-30)


def errstats(est, ref):
    """Mean, 99th percentile and maximum of |est - ref|, each in % of the
    mean |ref|. The mean equals relerr(). Percentiles are over every
    (column, activation vector) output of the tile."""
    scale = max(np.abs(ref).mean(), 1e-30)
    e = 100.0 * np.abs(est - ref) / scale
    return float(e.mean()), float(np.percentile(e, 99)), float(e.max())


def mesh_coeffs(G, r_sense, r_wl, r_drv, r_bl):
    """Effective coefficients a[k, i]: current into sense node k per volt on
    row i. The mesh is linear, so I_k = sum_i a[k, i] V_i exactly, and a
    depends only on the conductances and the wires -- it is known at compile
    time. One solve per row (the LU factor is reused)."""
    M = G.shape[0]
    return solve_mesh(G, np.eye(M), r_sense, 1.0, r_wl, r_drv, r_bl)


def mesh_gain(G, a):
    """Best single gain per column, by least squares of a[k, :] onto the
    target conductances G[:, k]. Uses no activation data."""
    g = G.T
    num = (a * g).sum(1)
    den = (a * a).sum(1)
    return np.where(den > 0, num / np.maximum(den, 1e-300), 1.0)


def differential(G_pair, V, solver, r_sense, vread, **kw):
    Gp, Gn = G_pair
    return (solver(Gp, V, r_sense, vread, **kw)
            - solver(Gn, V, r_sense, vread, **kw))


# =============================================================================
def analyse(M, K, P, r_wl, r_drv, r_bl, r_sense, vread, rng):
    """One operating point."""
    levels, V = make_tile(M, K, P, rng)
    Gp, Gn = fp2_conductances(levels)

    ideal = differential((Gp, Gn), V, solve_ideal, r_sense, vread)
    mesh = differential((Gp, Gn), V, solve_mesh, r_sense, vread,
                        r_wl=r_wl, r_drv=r_drv, r_bl=r_bl)

    # per-column loading constant, exactly as the project computes it
    cp = 1.0 + r_sense * Gp.sum(0)
    cn = 1.0 + r_sense * Gn.sum(0)
    mesh_p = solve_mesh(Gp, V, r_sense, vread, r_wl, r_drv, r_bl)
    mesh_n = solve_mesh(Gn, V, r_sense, vread, r_wl, r_drv, r_bl)
    col = mesh_p * cp[:, None] - mesh_n * cn[:, None]

    # Per-column gain fitted on held-out calibration patterns and tested on
    # unseen ones.
    n_cal = max(1, P // 2)
    Vc, Vt = V[:, :n_cal], V[:, n_cal:]
    if Vt.shape[1] == 0:                       # too few positions to hold out
        Vt = Vc
    ideal_c = differential((Gp, Gn), Vc, solve_ideal, r_sense, vread)
    col_c = (solve_mesh(Gp, Vc, r_sense, vread, r_wl, r_drv, r_bl) * cp[:, None]
             - solve_mesh(Gn, Vc, r_sense, vread, r_wl, r_drv, r_bl) * cn[:, None])
    num = (ideal_c * col_c).sum(axis=1)
    den = (col_c * col_c).sum(axis=1)
    gain = np.where(den > 1e-30, num / np.maximum(den, 1e-30), 1.0)

    ideal_t = differential((Gp, Gn), Vt, solve_ideal, r_sense, vread)
    col_t = (solve_mesh(Gp, Vt, r_sense, vread, r_wl, r_drv, r_bl) * cp[:, None]
             - solve_mesh(Gn, Vt, r_sense, vread, r_wl, r_drv, r_bl) * cn[:, None])
    colrow_err = relerr(col_t * gain[:, None], ideal_t)

    # Data-free gain from the full mesh: one least-squares constant per
    # bitline, fitted to the compile-time coefficients, not to activations.
    a_p = mesh_coeffs(Gp, r_sense, r_wl, r_drv, r_bl)
    a_n = mesh_coeffs(Gn, r_sense, r_wl, r_drv, r_bl)
    meshcal = (mesh_p * mesh_gain(Gp, a_p)[:, None]
               - mesh_n * mesh_gain(Gn, a_n)[:, None])

    col_m, col_99, col_mx = errstats(col, ideal)
    mc_m, mc_99, mc_mx = errstats(meshcal, ideal)
    return dict(
        M=M, r_lrs=R_LRS, r_access=R_ACCESS, r_sense=r_sense,
        r_wl=r_wl, r_drv=r_drv, r_bl=r_bl, level_ratio=level_ratio(),
        raw=relerr(mesh / mesh.std() * ideal.std(), ideal) if mesh.std() else 0.0,
        raw_uncal=relerr(mesh, ideal),
        col=col_m, col_p99=col_99, col_max=col_mx,
        meshcal=mc_m, meshcal_p99=mc_99, meshcal_max=mc_mx,
        colrow=colrow_err,
    )


def print_table(rows, key, label):
    print(f"\n{label:>12}{'raw err%':>11}{'col-cal%':>10}{'p99':>8}{'max':>8}"
          f"{'mesh-cal%':>11}{'p99':>8}{'max':>8}{'col+row%':>10}")
    print("-" * 86)
    for r in rows:
        print(f"{r[key]:>12}{r['raw_uncal']:>11.3f}{r['col']:>10.3f}"
              f"{r['col_p99']:>8.2f}{r['col_max']:>8.2f}{r['meshcal']:>11.3f}"
              f"{r['meshcal_p99']:>8.2f}{r['meshcal_max']:>8.2f}"
              f"{r['colrow']:>10.3f}")
    print("-" * 86)


# =============================================================================
def self_test():
    """Zero wire resistance must reproduce the shared-Rsense formula exactly."""
    print("=" * 62)
    print("SELF-TEST")
    print("=" * 62)
    rng = np.random.default_rng(7)
    M, K, P = 16, 8, 4
    levels, V = make_tile(M, K, P, rng)
    Gp, _ = fp2_conductances(levels)

    a = solve_bitline_only(Gp, V, R_SENSE_DEFAULT, VREAD_DEFAULT)
    b = solve_mesh(Gp, V, R_SENSE_DEFAULT, VREAD_DEFAULT,
                   r_wl=0.0, r_drv=0.0, r_bl=0.0)
    err = np.abs(a - b).max() / np.abs(a).max()
    print(f"  [1] mesh(R_wire=0) vs shared-Rsense formula: {err:.3e} relative")
    assert err < 1e-6, f"mesh solver disagrees with the project model: {err}"

    c = solve_ideal(Gp, V, R_SENSE_DEFAULT, VREAD_DEFAULT)
    cal = (1.0 + R_SENSE_DEFAULT * Gp.sum(0))
    d = b * cal[:, None]
    err2 = np.abs(c - d).max() / np.abs(c).max()
    print(f"  [2] per-column calibration recovers ideal:   {err2:.3e} relative")
    assert err2 < 1e-6, f"calibration identity broken: {err2}"

    e = solve_mesh(Gp, V, R_SENSE_DEFAULT, VREAD_DEFAULT,
                   r_wl=1.0, r_drv=50.0, r_bl=0.5)
    delta = np.abs(e - b).max() / np.abs(b).max()
    print(f"  [3] nonzero wire resistance changes result:  {delta:.3e} relative")
    assert delta > 1e-6, "wire resistance had no effect -- the model is inert"

    a_p = mesh_coeffs(Gp, R_SENSE_DEFAULT, 0.0, 0.0, 0.0)
    g_mesh = mesh_gain(Gp, a_p)
    err4 = np.abs(g_mesh - cal).max() / cal.max()
    print(f"  [4] mesh gain = 1 + Rs*G_col with ideal wires: {err4:.3e} relative")
    assert err4 < 1e-6, f"mesh gain disagrees with the lumped constant: {err4}"

    f = solve_mesh(Gp, V, R_SENSE_DEFAULT, VREAD_DEFAULT, 1.0, 50.0, 0.5)
    lin = mesh_coeffs(Gp, R_SENSE_DEFAULT, 1.0, 50.0, 0.5) @ (VREAD_DEFAULT * V)
    err5 = np.abs(f - lin).max() / np.abs(f).max()
    print(f"  [5] mesh is linear: I = a @ V with wires on:   {err5:.3e} relative")
    assert err5 < 1e-6, f"mesh is not linear in V: {err5}"

    set_device(r_access=1000.0)
    Gq, _ = fp2_conductances(levels)
    expect = 1.0 / (1.0 / Gp + 1000.0)
    err6 = np.abs(Gq - expect).max() / expect.max()
    lr = level_ratio()
    set_device()
    print(f"  [6] access resistance in series: {err6:.3e} relative; "
          f"level ratio 0.5 -> {lr:.3f} at 1 kohm")
    assert err6 < 1e-12 and lr > 0.5

    print("\n" + "=" * 62)
    print("SELF-TEST PASSED")
    print("=" * 62)


# =============================================================================
def main():
    ap = argparse.ArgumentParser(
        description="Wordline IR drop: magnitude, and whether it calibrates out.")
    ap.add_argument("--tile-m", type=int, default=128)
    ap.add_argument("--tile-k", type=int, default=16)
    ap.add_argument("--positions", type=int, default=32,
                    help="Activation vectors per point. The first is used to "
                         "fit the row gain, the rest to test it.")
    ap.add_argument("--r-wl", type=float, default=0.5,
                    help="Wordline metal resistance per cell pitch (ohm).")
    ap.add_argument("--r-drv", type=float, default=50.0,
                    help="Wordline driver output resistance (ohm).")
    ap.add_argument("--r-bl", type=float, default=0.5,
                    help="Bitline metal resistance per cell pitch (ohm).")
    ap.add_argument("--r-sense", type=float, default=R_SENSE_DEFAULT)
    ap.add_argument("--r-lrs", type=float, default=None,
                    help="Override R_LRS (ohm). Default 542.8.")
    ap.add_argument("--r-mid", type=float, default=None,
                    help="Override R_MID (ohm). Default 1099.8.")
    ap.add_argument("--r-hrs", type=float, default=None,
                    help="Override R_HRS (ohm). Default 218587.2.")
    ap.add_argument("--r-scale", type=float, default=1.0,
                    help="Multiply all three resistances; keeps the contrast "
                         "at 403 while R_LRS moves.")
    ap.add_argument("--r-access", type=float, default=0.0,
                    help="Series resistance per cell (ohm), a linear stand-in "
                         "for the access transistor.")
    ap.add_argument("--grid", action="store_true",
                    help="Sweep every combination of --sweep-m, "
                         "--sweep-rscale and --sweep-rsense at the given "
                         "wire values. One CSV row per point.")
    ap.add_argument("--sweep-rscale", default="1",
                    help="For --grid, e.g. 1,10,100 (R_LRS 0.54k, 5.4k, 54k).")
    ap.add_argument("--sweep-rsense", default=None,
                    help="For --grid, e.g. 20,835. Default: --r-sense.")
    ap.add_argument("--vread", type=float, default=VREAD_DEFAULT)
    ap.add_argument("--sweep-m", default=None, help="e.g. 32,64,128,256")
    ap.add_argument("--sweep-rwl", default=None, help="e.g. 0,0.25,0.5,1,2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-csv", default=None)
    ap.add_argument("--breakdown", action="store_true",
                    help="Isolate each interconnect parasitic one at a time. "
                         "Running them together conflates effects: bitline "
                         "metal resistance alone dominates, and leaving it on "
                         "while sweeping wordline resistance makes the "
                         "wordline look responsible for damage it did not do.")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    set_device(args.r_lrs, args.r_mid, args.r_hrs, args.r_scale, args.r_access)
    print(f"Device: R_LRS {R_LRS:.1f}, R_MID {R_MID:.1f}, R_HRS {R_HRS:.1f} ohm, "
          f"series {R_ACCESS:.1f} ohm, effective level ratio {level_ratio():.3f} "
          f"(FP2 needs 0.500)")

    rng = np.random.default_rng(args.seed)
    rows = []

    if args.grid:
        ms = [int(x) for x in (args.sweep_m or str(args.tile_m)).split(",")]
        scales = [float(x) for x in args.sweep_rscale.split(",")]
        rss = ([float(x) for x in args.sweep_rsense.split(",")]
               if args.sweep_rsense else [args.r_sense])
        print(f"\nGrid at R_wl {args.r_wl}, R_drv {args.r_drv}, "
              f"R_bl {args.r_bl} ohm per cell pitch, K={args.tile_k}, "
              f"{args.positions} activation vectors per point")
        print(f"{'M':>5}{'R_LRS':>9}{'R_s':>7}{'lvl':>7}{'raw%':>9}"
              f"{'col%':>8}{'p99':>8}{'max':>8}{'mesh%':>8}{'p99':>8}{'max':>8}")
        print("-" * 85)
        for sc in scales:
            set_device(args.r_lrs, args.r_mid, args.r_hrs,
                       args.r_scale * sc, args.r_access)
            for rs in rss:
                for M in ms:
                    r = analyse(M, args.tile_k, args.positions, args.r_wl,
                                args.r_drv, args.r_bl, rs, args.vread,
                                np.random.default_rng(args.seed))
                    rows.append(r)
                    print(f"{M:>5}{R_LRS:>9.0f}{rs:>7.0f}{r['level_ratio']:>7.3f}"
                          f"{r['raw_uncal']:>9.2f}{r['col']:>8.3f}"
                          f"{r['col_p99']:>8.2f}{r['col_max']:>8.2f}"
                          f"{r['meshcal']:>8.3f}{r['meshcal_p99']:>8.2f}"
                          f"{r['meshcal_max']:>8.2f}", flush=True)
        print("-" * 85)
        print("col%   per-bitline constant 1+Rs*G_col (the paper's method)")
        print("mesh%  per-bitline constant fitted by least squares to the full")
        print("       mesh coefficients; still data-free. It weights all rows")
        print("       equally, so it can be worse than col% for real inputs.")
        print("All errors in % of the mean |ideal output|; p99 and max over")
        print("every column x activation vector of the tile.")
        if args.out_csv:
            import csv
            with open(args.out_csv, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader(); w.writerows(rows)
            print(f"\nWrote {args.out_csv}")
        return

    if args.breakdown:
        cases = [
            ("ideal wires (sanity check)", 0.0, 0.0, 0.0),
            ("wordline metal 0.1 ohm",     0.1, 0.0, 0.0),
            ("wordline metal 0.5 ohm",     0.5, 0.0, 0.0),
            ("wordline metal 1.0 ohm",     1.0, 0.0, 0.0),
            ("wordline driver 25 ohm",     0.0, 25.0, 0.0),
            ("wordline driver 50 ohm",     0.0, 50.0, 0.0),
            ("wordline driver 100 ohm",    0.0, 100.0, 0.0),
            ("bitline metal 0.1 ohm",      0.0, 0.0, 0.1),
            ("bitline metal 0.5 ohm",      0.0, 0.0, 0.5),
            ("bitline metal 1.0 ohm",      0.0, 0.0, 1.0),
            ("all three, mid values",      0.5, 50.0, 0.5),
        ]
        print(f"\nInterconnect parasitic breakdown, M={args.tile_m}, "
              f"K={args.tile_k}")
        print(f"{'case':<32}{'raw err%':>11}{'col-cal%':>10}{'p99':>8}"
              f"{'mesh-cal%':>11}{'p99':>8}")
        print("-" * 80)
        out = []
        for label, rw, rd, rb in cases:
            r = analyse(args.tile_m, args.tile_k, args.positions, rw, rd, rb,
                        args.r_sense, args.vread,
                        np.random.default_rng(args.seed))
            print(f"{label:<32}{r['raw_uncal']:>11.3f}{r['col']:>10.3f}"
                  f"{r['col_p99']:>8.2f}{r['meshcal']:>11.3f}"
                  f"{r['meshcal_p99']:>8.2f}")
            out.append(dict(case=label, r_wl=rw, r_drv=rd, r_bl=rb,
                            r_lrs=R_LRS, r_access=R_ACCESS, r_sense=args.r_sense,
                            raw_pct=r['raw_uncal'], col_calib_pct=r['col'],
                            col_calib_p99=r['col_p99'], col_calib_max=r['col_max'],
                            meshcal_pct=r['meshcal'], meshcal_p99=r['meshcal_p99'],
                            meshcal_max=r['meshcal_max']))
        print("-" * 80)
        print("The sanity row must be ~0 after calibration. Any row far above")
        print("it is a parasitic the per-column constant does NOT model:")
        print("it corrects R_SENSE loading only, and distributed wire")
        print("resistance is not a single lumped term per column.")
        if args.out_csv:
            import csv
            with open(args.out_csv, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
                w.writeheader(); w.writerows(out)
            print(f"\nWrote {args.out_csv}")
        return

    if args.sweep_m:
        for M in [int(x) for x in args.sweep_m.split(",")]:
            print(f"  solving M={M} ...", flush=True)
            rows.append(analyse(M, args.tile_k, args.positions, args.r_wl,
                                args.r_drv, args.r_bl, args.r_sense,
                                args.vread, rng))
        print_table(rows, "M", "tile height")
    elif args.sweep_rwl:
        for rw in [float(x) for x in args.sweep_rwl.split(",")]:
            print(f"  solving R_wl={rw} ...", flush=True)
            rows.append(analyse(args.tile_m, args.tile_k, args.positions, rw,
                                args.r_drv, args.r_bl, args.r_sense,
                                args.vread, rng))
        print_table(rows, "r_wl", "R_wl (ohm)")
    else:
        rows.append(analyse(args.tile_m, args.tile_k, args.positions, args.r_wl,
                            args.r_drv, args.r_bl, args.r_sense, args.vread, rng))
        print_table(rows, "M", "tile height")

    print("\nINTERPRETATION")
    print("  raw err%    mesh solve against ideal, no correction")
    print("  col-calib%  the project's per-column constant only")
    print("  col+row%    plus a per-row gain FITTED on one activation pattern")
    print("              and applied to unseen ones")
    print()
    print("  col+row << col  -> wordline error is largely a compile-time")
    print("                     constant and is correctable.")
    print("  col+row ~= col  -> residual is activation-dependent; only the")
    print("                     bitline term is correctable.")

    if args.out_csv and rows:
        import csv
        with open(args.out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        print(f"\nWrote {args.out_csv}")


if __name__ == "__main__":
    main()
