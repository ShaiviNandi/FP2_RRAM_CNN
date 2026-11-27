#!/usr/bin/env python3
"""wire_mesh.py
Compile-time coefficients of a single-readout ReRAM tile with wire resistance.

Used by analog_eval.py (--r-wl/--r-drv/--r-bl) to run whole networks with
distributed wire resistance. Kept free of torch so that worker processes
start fast.

With all wire resistances -> 0, A[k, i] -> (G+ - G-)[i, k] / (1 + Rs * sum(G+ + G-)),
the shared-sense formula used everywhere else; --self-test checks that."""
import contextlib
import hashlib
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

# Ideal-wire floor. A wire conductance far above the cell conductance wrecks
# the conditioning of the LU solve; 1e-6 ohm is 1e-10 of a 54 kohm cell.
IDEAL_WIRE = 1e-6


def mesh_single(Gp, Gn, r_sense, r_wl, r_drv, r_bl):
    """A[k, i] in amperes per volt, shape [Kc, M]. Gp, Gn: [M, Kc] siemens."""
    Gp = np.asarray(Gp, dtype=np.float64)
    Gn = np.asarray(Gn, dtype=np.float64)
    M, Kc = Gp.shape
    r_wl, r_drv, r_bl = (max(r, IDEAL_WIRE) for r in (r_wl, r_drv, r_bl))
    MK = M * Kc
    N = 4 * MK
    I, K = np.meshgrid(np.arange(M), np.arange(Kc), indexing="ij")
    wlp = I * Kc + K
    wln = MK + wlp
    J, K2 = np.meshgrid(np.arange(2 * M), np.arange(Kc), indexing="ij")
    bl = 2 * MK + J * Kc + K2

    ea, eb, eg = [], [], []

    def edge(a, b, g):
        ea.append(a.ravel())
        eb.append(b.ravel())
        eg.append(np.broadcast_to(np.asarray(g, dtype=np.float64), a.shape).ravel())

    edge(wlp, bl[0::2], Gp)                      # + cells
    edge(wln, bl[1::2], Gn)                      # - cells
    if Kc > 1:
        edge(wlp[:, :-1], wlp[:, 1:], 1.0 / r_wl)
        edge(wln[:, :-1], wln[:, 1:], 1.0 / r_wl)
    edge(bl[:-1], bl[1:], 1.0 / r_bl)
    a = np.concatenate(ea)
    b = np.concatenate(eb)
    g = np.concatenate(eg)
    g_drv = 1.0 / r_drv
    d_idx = np.concatenate([wlp[:, 0], wln[:, 0], bl[-1]])
    d_val = np.concatenate([np.full(M, g_drv), np.full(M, g_drv),
                            np.full(Kc, 1.0 / r_sense)])
    rows = np.concatenate([a, b, a, b, d_idx])
    cols = np.concatenate([a, b, b, a, d_idx])
    vals = np.concatenate([g, g, -g, -g, d_val])
    Y = sp.csc_matrix((vals, (rows, cols)), shape=(N, N))
    lu = spla.splu(Y)
    rhs = np.zeros((N, M))
    rhs[wlp[:, 0], np.arange(M)] = g_drv
    rhs[wln[:, 0], np.arange(M)] = -g_drv
    X = lu.solve(rhs)
    return X[bl[-1]] / r_sense


def _job(args):
    Gp, Gn, r_sense, r_wl, r_drv, r_bl = args
    return mesh_single(Gp, Gn, r_sense, r_wl, r_drv, r_bl)


_POOL = None
_POOL_N = 0


@contextlib.contextmanager
def _light_workers():
    """While worker processes start: (1) one BLAS/OpenMP thread each, so N
    workers do not start N x (all cores) spinning threads; (2) hide the main
    script from multiprocessing, so a spawned worker imports only this module
    (numpy + scipy), not analog_eval.py and torch."""
    main = sys.modules.get("__main__")
    saved_file = getattr(main, "__file__", None)
    saved_env = {k: os.environ.get(k) for k in
                 ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
    for k in saved_env:
        os.environ[k] = "1"
    if saved_file is not None and getattr(main, "__spec__", None) is None:
        del main.__file__
    try:
        yield
    finally:
        if saved_file is not None and not hasattr(main, "__file__"):
            main.__file__ = saved_file
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _warm(_):
    return os.getpid(), "torch" in sys.modules


def _importable(fn):
    """The worker must find fn by module name: when this file runs as a
    script, its functions live in __main__, which the workers do not load."""
    import importlib
    return getattr(importlib.import_module("wire_mesh"), fn.__name__)


def _pool(workers):
    global _POOL, _POOL_N
    if workers <= 1:
        return None
    if _POOL is None or _POOL_N != workers:
        if _POOL is not None:
            _POOL.shutdown()
        import multiprocessing as mp
        # spawn, not fork: the parent may hold a CUDA context.
        with _light_workers():
            _POOL = ProcessPoolExecutor(max_workers=workers,
                                        mp_context=mp.get_context("spawn"))
            # Start every worker now, inside the context above.
            list(_POOL.map(_importable(_warm), range(4 * workers)))
        _POOL_N = workers
    return _POOL


def layer_coeffs(Gp, Gn, tile_k, r_sense, r_wl, r_drv, r_bl,
                 workers=1, cache_dir=None, label=None):
    """Coefficients for a whole layer. Gp, Gn: [T, M, K] numpy (tiles along
    the first axis, as AnalogConv2d.Gb stores them). Returns A [T, M, K]
    such that the current into column k of tile t is sum_i A[t,i,k] V[t,i].
    Columns are grouped tile_k at a time: tile_k columns share a wordline."""
    Gp = np.ascontiguousarray(Gp, dtype=np.float64)
    Gn = np.ascontiguousarray(Gn, dtype=np.float64)
    T, M, K = Gp.shape
    path = None
    if cache_dir:
        h = hashlib.sha1()
        h.update(Gp.tobytes()); h.update(Gn.tobytes())
        h.update(repr((T, M, K, tile_k, float(r_sense), float(r_wl),
                       float(r_drv), float(r_bl), IDEAL_WIRE, 1)).encode())
        os.makedirs(cache_dir, exist_ok=True)
        path = os.path.join(cache_dir, h.hexdigest() + ".npy")
        if os.path.exists(path):
            if label:
                print(f"    mesh {label}: cached", flush=True)
            return np.load(path)
    jobs, where = [], []
    for t in range(T):
        for k0 in range(0, K, tile_k):
            k1 = min(k0 + tile_k, K)
            jobs.append((Gp[t, :, k0:k1], Gn[t, :, k0:k1], r_sense, r_wl,
                         r_drv, r_bl))
            where.append((t, k0, k1))
    t0 = time.time()
    pool = _pool(workers)
    res = (pool.map(_importable(_job), jobs, chunksize=max(1, min(16, len(jobs) // (4 * workers))))
           if pool else map(_job, jobs))
    A = np.zeros((T, M, K))
    for (t, k0, k1), a in zip(where, res):
        A[t, :, k0:k1] = a.T
    if label:
        dt = time.time() - t0
        print(f"    mesh {label}: {len(jobs)} tiles of {M}x{tile_k}, {dt:.0f} s "
              f"({1000 * dt / max(len(jobs), 1) * max(workers, 1):.0f} ms per tile per worker)",
              flush=True)
    if path:
        np.save(path, A)
    return A


def self_test():
    ok = True
    rng = np.random.default_rng(0)
    R = {0.0: 218587.2e2, 0.5: 1099.8e2, 1.0: 542.8e2}
    print("[1] ideal wires reproduce the shared-sense formula")
    for M in (8, 32, 128):
        lv = rng.choice([0, .5, 1, -.5, -1], size=(M, 16))
        mag = np.vectorize(lambda v: 1.0 / R[abs(v)])(lv)
        Gp = np.where(lv > 0, mag, 1.0 / R[0.0])
        Gn = np.where(lv < 0, mag, 1.0 / R[0.0])
        A = mesh_single(Gp, Gn, 835.0, 0, 0, 0)
        ref = (Gp - Gn).T / (1 + 835.0 * (Gp.sum(0) + Gn.sum(0)))[:, None]
        e = np.abs(A - ref).max() / np.abs(ref).max()
        print(f"    M={M:4d}: max error {e:.1e} of the largest coefficient")
        ok &= e < 1e-4
    print("[2] one column, one row, wires: series circuit by hand")
    g = 1e-4; rs, rw, rd, rb = 100.0, 0.5, 50.0, 0.5
    A = mesh_single(np.array([[g]]), np.array([[0.0]]), rs, rw, rd, rb)
    # +V -> Rd -> 1/g -> tap 0 -> Rb -> tap 1 -> Rs; the - wordline is open.
    hand = 1.0 / (rd + 1.0 / g + rb + rs)
    print(f"    mesh {A[0,0]:.9e}  hand {hand:.9e}")
    ok &= abs(A[0, 0] - hand) / hand < 1e-9
    print("[0] workers start light (no torch, one BLAS thread)")
    import torch  # noqa: F401  -- the parent has torch, as in analog_eval
    p = _pool(2)
    info = list(p.map(_importable(_warm), range(8)))
    light = not any(t for _, t in info)
    print(f"    {len(set(pid for pid, _ in info))} workers, torch imported in a worker: {not light}")
    ok &= light
    print("[3] layer_coeffs: tiling, column groups, serial == parallel, cache")
    Gp = rng.uniform(0, 2e-5, size=(3, 16, 40)); Gn = rng.uniform(0, 2e-5, size=(3, 16, 40))
    a1 = layer_coeffs(Gp, Gn, 16, 835, .5, 50, .5, workers=1)
    a2 = layer_coeffs(Gp, Gn, 16, 835, .5, 50, .5, workers=2)
    direct = mesh_single(Gp[1, :, 16:32], Gn[1, :, 16:32], 835, .5, 50, .5).T
    import tempfile
    d = tempfile.mkdtemp()
    layer_coeffs(Gp, Gn, 16, 835, .5, 50, .5, cache_dir=d)
    a3 = layer_coeffs(Gp, Gn, 16, 835, .5, 50, .5, cache_dir=d)
    same = np.array_equal(a1, a2) and np.allclose(a1[1, :, 16:32], direct) and np.array_equal(a1, a3)
    print(f"    shape {a1.shape}; serial == parallel == cached, groups placed right: {same}")
    ok &= same
    print("SELF-TEST PASSED" if ok else "SELF-TEST FAILED")
    return 0 if ok else 1


def bench(workers):
    """Time one tile at each M, serial and in the pool, and project the
    ResNet-18 total (tile counts at tile_k=16)."""
    rng = np.random.default_rng(1)
    tiles = {32: 21856, 64: 10928, 128: 5464, 256: 2732}
    total = 0.0
    for M, n in tiles.items():
        g = lambda: rng.uniform(0, 2e-5, size=(M, 16))
        t0 = time.time(); mesh_single(g(), g(), 835, .5, 50, .5); ser = time.time() - t0
        n_job = 4 * max(workers, 1)
        Gp = rng.uniform(0, 2e-5, size=(n_job, M, 16)); Gn = rng.uniform(0, 2e-5, size=(n_job, M, 16))
        _pool(workers)
        t0 = time.time(); layer_coeffs(Gp, Gn, 16, 835, .5, 50, .5, workers=workers)
        par = (time.time() - t0) / n_job
        total += par * n
        print(f"M={M:4d}: serial {ser*1000:7.1f} ms/tile   {workers} workers "
              f"{par*1000:7.1f} ms/tile   ResNet-18 ({n} tiles) ~{par*n/60:5.1f} min", flush=True)
    print(f"all four M: ~{total/60:.0f} min of mesh building (once; then cached)")


if __name__ == "__main__":
    if "--bench" in sys.argv:
        w = int(sys.argv[sys.argv.index("--bench") + 1]) if len(sys.argv) > sys.argv.index("--bench") + 1 else 8
        bench(w)
        sys.exit(0)
    sys.exit(self_test())
