#!/usr/bin/env python3
"""analog_eval.py
End-to-end Top-1 accuracy with every convolution executed through the ACTUAL
resistive-divider crossbar, not through a digital surrogate.

So the chain of evidence is: ngspice -> golden_array_matmul -> this. Every link
is checked, and the accuracy number at the end is a circuit-exact DC result
rather than a noise-injection approximation.

What it models now:
ADC quantization of each bitline voltage (--adc-bits), log-normal programming
scatter frozen per device (--variability), and power-law conductance drift with
state-dependent and cell-to-cell-dispersed exponents (--drift).

Usage:
    python3 analog_eval.py --self-test           # no data, no GPU needed

    python3 analog_eval.py --checkpoint qat_b128.pth --block-size 128         --data-dir ./data --max-images 2000

    python3 analog_eval.py --sweep 32,64,128,256 --data-dir ./data         --max-images 2000 --out-csv analog_accuracy.csv"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torchvision
    import torchvision.transforms as T
    TORCH_OK = True
except ImportError:
    TORCH_OK = False

import crossbar_array_test as cb
import column_mac_test as col

DTYPE = {"float32": None, "float64": None}   # filled in below if torch imported
if TORCH_OK:
    DTYPE = {"float32": torch.float32, "float64": torch.float64}

R_LRS = col.R_FOR_MAGNITUDE[1.0]
R_MID = col.R_FOR_MAGNITUDE[0.5]
R_HRS = col.R_FOR_MAGNITUDE[0.0]
R_ACCESS = 0.0          # series resistance per cell (access transistor), ohm
G_LRS = 1.0 / R_LRS
# Readout topology, set by configure():
#   "split"  two bitlines per column, one ADC each, subtracted digitally
#            (the design in the paper; calibration scales each branch)
#   "single" sign-weighted 2T2R: negative cells driven with -V, both cells
#            summed on one node, one ADC per column quantizes the difference
SENSE = "split"
# Distributed wire resistance, set by configure(). None = ideal wires (the
# lumped shared-sense model). Otherwise a dict with r_wl, r_drv, r_bl (ohm per
# cell pitch / per driver), the worker count and a cache directory for the
# compile-time mesh coefficients (see wire_mesh.py). 'single' readout only.
WIRE = None
# N > 0 = unsigned N-bit levels on [0, clip], clip fitted per layer on the
# calibration images: 'max' or a percentile such as 99.99. Applied in every
# mode, including 'ideal', so the digital ceiling sees the same activations as
# the analog readout.
ACT_BITS = 0
ACT_CLIP = "max"
# Stored per-bitline correction factor alpha: 0 = float, N > 0 = N-bit
# fixed point, affine over the layer's [alpha_min, alpha_max] (two constants
# per layer). The E8M0 block scale stays a separate shift.
ALPHA_BITS = 0
# True only inside calibrate_layers: lets a layer with activation
# quantization run before its clip is fitted.
_CALIBRATING = False


def configure(r_scale=1.0, r_access=0.0, sense="split", r_wl=0.0, r_drv=0.0,
              r_bl=0.0, wire_workers=1, wire_cache=None,
              wire_correction="loading", act_bits=0, act_clip="max",
              alpha_bits=0):
    """Set the device point and the readout topology for every layer built after
    this call. r_scale multiplies all three resistances, so the LRS/HRS
    contrast stays fixed while R_LRS moves."""
    global R_LRS, R_MID, R_HRS, R_ACCESS, G_LRS, SENSE, WIRE
    global ACT_BITS, ACT_CLIP, ALPHA_BITS
    ACT_BITS, ALPHA_BITS = int(act_bits), int(alpha_bits)
    ACT_CLIP = act_clip if act_clip == "max" else float(act_clip)
    if sense not in ("split", "single"):
        raise ValueError(f"unknown sense {sense!r}")
    if wire_correction not in ("loading", "mesh"):
        raise ValueError(f"unknown wire_correction {wire_correction!r}")
    if r_wl > 0 or r_drv > 0 or r_bl > 0:
        if sense != "single":
            raise NotImplementedError("wire resistance is modelled for the "
                                      "'single' readout only")
        WIRE = dict(r_wl=r_wl, r_drv=r_drv, r_bl=r_bl, workers=wire_workers,
                    cache=wire_cache, correction=wire_correction)
    else:
        WIRE = None
    R_LRS = col.R_FOR_MAGNITUDE[1.0] * r_scale
    R_MID = col.R_FOR_MAGNITUDE[0.5] * r_scale
    R_HRS = col.R_FOR_MAGNITUDE[0.0] * r_scale
    R_ACCESS = r_access
    G_LRS = 1.0 / (R_LRS + R_ACCESS)
    SENSE = sense


# =============================================================================
# Vectorised exact crossbar
# =============================================================================
def fp2_resistances(Wq):
    """FP2 levels -> (Rp, Rn), mirroring crossbar_array_test.decompose_differential."""
    mag = Wq.abs()
    r_mag = torch.where(mag > 0.75, torch.full_like(Wq, R_LRS),
             torch.where(mag > 0.25, torch.full_like(Wq, R_MID),
                         torch.full_like(Wq, R_HRS)))
    pos = Wq >= 0
    hrs = torch.full_like(Wq, R_HRS)
    Rp = torch.where(pos, r_mag, hrs)
    Rn = torch.where(pos, hrs, r_mag)
    # The access transistor is in series with every cell (linear stand-in).
    return Rp + R_ACCESS, Rn + R_ACCESS


def analog_matmul(Wq, V, r_sense, vread, mode="analog"):
    """Exact nodal solve for one M x K tile against P activation vectors.

    Wq: [M, K] quantized FP2 levels.  V: [M, P] activations (unscaled).
    Returns [K, P] differential current, in the same units as
    cb.golden_array_matmul.

    mode:
      "analog"    the raw shared-Rsense readout, matching golden_array_matmul.
      "corrected" the same readout with the per-column loading gain divided
                  back out (see below).
      "ideal"     the Rsense->0 limit, i.e. the digital-exact FP2 dot product
                  expressed in the same current units. Use as the baseline.

    The correction is also NOT free in silicon: it needs one multiplier and
    one stored constant per column, and it assumes the programmed
    conductances are known exactly, which after write-verify they roughly
    are and after drift they are not."""
    Rp, Rn = fp2_resistances(Wq)
    G = (1.0 / Rp, 1.0 / Rn, 1.0 / Rp, 1.0 / Rn)
    return analog_matmul_G(G, V, r_sense, vread, mode)


def quantize_adc(v, bits, fs):
    """Signed uniform mid-tread quantizer over +-fs."""
    if not bits or bits <= 0:
        return v
    levels = 2 ** (bits - 1)
    lsb = fs / max(levels - 1, 1)
    return torch.clamp(torch.round(v / lsb), -levels, levels - 1) * lsb


def analog_matmul_G(G, V, r_sense, vread, mode="analog", adc_bits=0, adc_fs=None):
    """The solve, given conductances directly."""
    Gp, Gn, Gp_cal, Gn_cal = G
    Vw = vread * V

    if mode == "ideal":
        return (Gp_cal - Gn_cal).t() @ Vw

    inv_rs = 1.0 / r_sense
    sum_gp, sum_gn = Gp.sum(0), Gn.sum(0)
    v_blp = (Gp.t() @ Vw) / (sum_gp + inv_rs).unsqueeze(1)
    v_bln = (Gn.t() @ Vw) / (sum_gn + inv_rs).unsqueeze(1)

    if adc_bits:
        # Full scale. `None` auto-ranges per call from the observed peak, i.e.
        # a perfect AGC using the whole converter range.
        fs = adc_fs
        if fs is None:
            fs = float(torch.maximum(v_blp.abs().max(), v_bln.abs().max()))
            fs = max(fs, 1e-18)
        v_blp = quantize_adc(v_blp, adc_bits, fs)
        v_bln = quantize_adc(v_bln, adc_bits, fs)

    i_p, i_n = v_blp / r_sense, v_bln / r_sense

    if mode == "corrected":
        i_p = i_p * (1.0 + r_sense * Gp_cal.sum(0)).unsqueeze(1)
        i_n = i_n * (1.0 + r_sense * Gn_cal.sum(0)).unsqueeze(1)
    elif mode != "analog":
        raise ValueError(f"unknown mode {mode!r}")
    return i_p - i_n


def apply_drift(G, t_s, nu_lrs, nu_hrs, nu_sigma, gen, t_ref=1.0):
    """Conductance relaxation over time: G(t) = G(t_ref) * (t/t_ref)^(-nu).

    G is split by magnitude rather than by a stored mask: cells above the
    geometric mean of G_LRS and G_HRS are treated as programmed-on."""
    if t_s <= t_ref:
        return G
    g_split = math.sqrt((1.0 / R_LRS) * (1.0 / R_HRS))
    nu = torch.where(G > g_split,
                     torch.full_like(G, nu_lrs), torch.full_like(G, nu_hrs))
    if nu_sigma > 0:
        noise = torch.randn(G.shape, generator=gen, dtype=G.dtype, device="cpu")
        nu = nu + nu_sigma * noise.to(G.device)
    return G * torch.pow(torch.tensor(t_s / t_ref, dtype=G.dtype,
                                      device=G.device), -nu)


def fmt_time(t_s):
    for div, unit in ((31536000.0, "y"), (2592000.0, "mo"), (86400.0, "d"),
                      (3600.0, "h"), (60.0, "min")):
        if t_s >= div:
            return f"{t_s/div:g}{unit}"
    return f"{t_s:g}s"


def perturb_conductance(G, sigma, gen):
    """Log-normal device-to-device variability on a programmed conductance."""
    if sigma <= 0:
        return G
    # Draw on CPU and move: a torch.Generator is bound to one device type, and
    # seeding a CUDA generator does not reproduce a CPU one anyway.
    noise = torch.randn(G.shape, generator=gen, dtype=G.dtype, device="cpu")
    return G * torch.exp(sigma * noise.to(G.device))


def quantize_scale_e8m0(scale, mode="e8m0", eps=1e-8):
    if mode == "none":
        return scale
    exp = torch.ceil(torch.log2(scale.clamp_min(eps))).clamp(-128.0, 127.0)
    pow2 = torch.pow(2.0, exp)
    if mode == "e8m0":
        return pow2
    mant = torch.ceil((scale / pow2) * 128.0) / 128.0
    return (pow2 * mant).clamp_min(eps)


def quantize_blocks(W_MK, block, scale_mode):
    """[M,K] float -> ([M,K] FP2 levels, [n_blocks,K] scales), blocks along M.
    Same partition as benchmark_resnet18.weight_scale_factor."""
    M, K = W_MK.shape
    n_full, rem = M // block, M % block
    Wq = torch.zeros_like(W_MK)
    scales = []
    if n_full:
        h = W_MK[: n_full * block].reshape(n_full, block, K)
        s = quantize_scale_e8m0(h.abs().amax(dim=1).clamp_min(1e-8), scale_mode)  # [n_full,K]
        Wq[: n_full * block] = torch.clamp(
            torch.round(h / s.unsqueeze(1) * 2.0) / 2.0, -1.0, 1.0).reshape(-1, K)
        scales.append(s)
    if rem:
        t = W_MK[n_full * block:]
        s = quantize_scale_e8m0(t.abs().amax(dim=0, keepdim=True).clamp_min(1e-8), scale_mode)
        Wq[n_full * block:] = torch.clamp(torch.round(t / s * 2.0) / 2.0, -1.0, 1.0)
        scales.append(s)
    return Wq, torch.cat(scales, dim=0)


class AnalogConv2d(nn.Module):
    """Conv2d whose forward is im2col + tiled exact-crossbar matmul."""

    def __init__(self, conv, block, tile_k, r_sense, vread, scale_mode, device,
                 mode="analog", sigma=0.0, gen=None, calib_knows_actual=False,
                 adc_bits=0, adc_fs=None, dtype=torch.float32,
                 drift_t=0.0, nu_lrs=0.01, nu_hrs=0.05, nu_sigma=0.004,
                 recalibrate=False, timelaw=False):
        super().__init__()
        self.mode = mode
        self.sigma = sigma
        self.calib_knows_actual = calib_knows_actual
        self._gen = gen
        self.adc_bits = adc_bits
        self.sense = SENSE
        self.n_branch = 2 if self.sense == "split" else 1
        # Full scale: None (oracle), or one tensor per ADC branch, each
        # broadcastable to [T, K, P].
        self.adc_fs = (None if adc_fs is None else
                       [torch.as_tensor(adc_fs)] * self.n_branch)
        # Running per-bitline peaks while an ADC full-scale calibration pass
        # runs (see calibrate_adc_fs).
        self._fs_cal = None
        # True while calibrate_adc_fs fits this layer or a layer upstream of
        # it: the ADC passes the bitline voltage through unquantized.
        self._adc_bypass = False
        self.stride, self.padding = conv.stride, conv.padding
        self.kh, self.kw = conv.kernel_size
        self.out_ch = conv.out_channels
        self.bias = conv.bias
        self.block, self.tile_k = block, tile_k
        self.r_sense, self.vread = r_sense, vread

        self.dtype = dtype
        W = conv.weight.detach().to(dtype)
        W_MK = W.reshape(self.out_ch, -1).t().contiguous().to(device)   # [M,K]
        self.Wq, self.scale = quantize_blocks(W_MK, block, scale_mode)
        self.M, self.K = W_MK.shape
        self.m_ranges = [(i, min(i + block, self.M)) for i in range(0, self.M, block)]
        self.k_ranges = [(i, min(i + tile_k, self.K)) for i in range(0, self.K, tile_k)]

        # Conductances are resolved ONCE here, not per forward pass.
        Rp_nom, Rn_nom = fp2_resistances(self.Wq)
        Gp_nom, Gn_nom = 1.0 / Rp_nom, 1.0 / Rn_nom
        Gp_act = perturb_conductance(Gp_nom, sigma, gen)
        Gn_act = perturb_conductance(Gn_nom, sigma, gen)
        # What the calibration LUT believes. Blind calibration uses the target
        # conductance; measured-alpha calibration reads the real one back.
        Gp_cal = Gp_act if calib_knows_actual else Gp_nom
        Gn_cal = Gn_act if calib_knows_actual else Gn_nom

        # Calibration constants are computed at deployment, so by default they
        # carry the full drift error accumulated since. --recalibrate models a
        # field refresh that re-reads the array and recomputes them, bounding
        # what any calibration policy can achieve.
        self.refresh_gain = None
        # The chip as deployed, before drift. The ADC full scale is set once at
        # deployment, so a drifted array must be ranged from THESE conductances
        # unless a field refresh re-ranges it (see set_deployment_state).
        G_t0 = (Gp_act, Gn_act) if drift_t > 0 else None
        if drift_t > 0:
            Gp_act = apply_drift(Gp_act, drift_t, nu_lrs, nu_hrs, nu_sigma, gen)
            Gn_act = apply_drift(Gn_act, drift_t, nu_lrs, nu_hrs, nu_sigma, gen)
            if recalibrate:
                Gp_cal, Gn_cal = Gp_act, Gn_act
                # Drift changes the weights, not just the loading.
                D_nom = Gp_nom - Gn_nom
                D_act = Gp_act - Gn_act
                num = (D_nom * D_nom).sum(0)
                den = (D_nom * D_act).sum(0)
                den = torch.where(den.abs() > 1e-30, den, torch.ones_like(den))
                self.refresh_gain = torch.where(num > 0, num / den,
                                                torch.ones_like(num))   # [K]
        # Time-law prediction (no read-back). In the lumped model, a column
        # whose cells all drift as G0 (t/t0)^-nu needs
        #     alpha(t) = (t/t0)^nu + R_s G_col,0 = alpha_0 - 1 + (t/t0)^nu,
        self.alpha_shift = 0.0
        self.nu_bar = None
        if timelaw and drift_t > 1.0 and not recalibrate:
            g_split = math.sqrt((1.0 / R_LRS) * (1.0 / R_HRS))
            Gc = torch.cat([Gp_cal.reshape(-1), Gn_cal.reshape(-1)])
            nu = torch.where(Gc > g_split, torch.full_like(Gc, nu_lrs),
                             torch.full_like(Gc, nu_hrs))
            self.nu_bar = float((Gc * nu).sum() / Gc.sum().clamp_min(1e-300))
            self.alpha_shift = float(drift_t ** self.nu_bar - 1.0)
        self.G = (Gp_act, Gn_act, Gp_cal, Gn_cal)

        # --- batched tile layout -------------------------------------------
        # One bmm over all M-tiles rather than a Python loop.
        self.T = (self.M + block - 1) // block
        self.Mpad = self.T * block
        pad = self.Mpad - self.M
        def _tile(g):
            if pad:
                g = torch.cat([g, torch.zeros(pad, self.K, dtype=g.dtype,
                                              device=g.device)], dim=0)
            return g.reshape(self.T, block, self.K).contiguous()

        self.Gb = [_tile(g) for g in self.G]
        self._t0 = (_tile(G_t0[0]), _tile(G_t0[1])) if G_t0 is not None else None
        self._drifted = None
        self.sum_gp = self.Gb[0].sum(1)        # [T,K]  actual, for the solve
        self.sum_gn = self.Gb[1].sum(1)
        self.corr_p = 1.0 + r_sense * self.Gb[2].sum(1)   # believed, for calib
        self.corr_n = 1.0 + r_sense * self.Gb[3].sum(1)
        # Sign-weighted single node: both cells load the same node, so the
        # gain is set by the sum of both conductance sums.
        self.corr_s = 1.0 + r_sense * (self.Gb[2].sum(1) + self.Gb[3].sum(1))
        # Wire resistance: the compile-time mesh coefficients replace the
        # lumped shared-sense solve (single readout only, see configure).
        self.wire = WIRE if self.mode != "ideal" else None
        self.A = None
        self.alpha_bits = ALPHA_BITS
        if self.wire is not None:
            self._build_wire()
        self._quantize_alpha()
        # Activation DAC (see ACT_BITS). The clip is fitted by calibrate_layers
        # before any test image is seen.
        self.act_bits, self.act_clip_mode = ACT_BITS, ACT_CLIP
        self.act_clip = None
        self._act_cal = None
        self.scale_b = self.scale.contiguous()            # [T,K]

    def _quantize_alpha(self):
        """Round every stored correction factor to ALPHA_BITS, affine over
        the layer's own range. No-op for float factors."""
        b = getattr(self, "alpha_bits", 0)
        if not b:
            return
        n = 2 ** b - 1
        for name in ("corr_s", "corr_p", "corr_n"):
            t = getattr(self, name, None)
            if t is None or not torch.is_tensor(t):
                continue
            lo, hi = t.min(), t.max()
            if float(hi - lo) <= 0:
                continue
            step = (hi - lo) / n
            setattr(self, name, lo + torch.round((t - lo) / step) * step)

    # --- activation DAC ---------------------------------------------------
    def begin_act_calibration(self):
        self._act_cal = {"max": 0.0, "samples": []}

    def record_act(self, x):
        """Per image, a fixed-stride sample of at most 2048 input values,
        plus the exact running max. Batch-size independent."""
        c = self._act_cal
        x = x.detach().to(torch.float64)
        c["max"] = max(c["max"], float(x.max()))
        flat = x.reshape(x.shape[0], -1)
        stride = max(1, flat.shape[1] // 2048)
        c["samples"].append(flat[:, ::stride].reshape(-1).cpu())

    def end_act_calibration(self):
        c = self._act_cal
        if self.act_clip_mode == "max":
            clip = c["max"]
        else:
            allv = torch.cat(c["samples"])
            clip = float(torch.quantile(allv, float(self.act_clip_mode) / 100.0))
        self.act_clip = max(clip, 1e-12)
        self._act_cal = None

    def quantize_act(self, V):
        n = 2 ** self.act_bits - 1
        step = self.act_clip / n
        return torch.round(V.clamp(0.0, self.act_clip) / step) * step

    def _build_wire(self):
        """Mesh coefficients from the ACTUAL conductances (the physics), and, with
        wire_correction='mesh', the least-squares gain per column fitted to
        them against the TARGET differential conductance."""
        import wire_mesh
        w = self.wire
        A = wire_mesh.layer_coeffs(
            self.Gb[0].double().cpu().numpy(), self.Gb[1].double().cpu().numpy(),
            self.tile_k, self.r_sense, w["r_wl"], w["r_drv"], w["r_bl"],
            workers=w["workers"], cache_dir=w["cache"],
            label=f"{self.T} x {-(-self.K // self.tile_k)} tile groups")
        self.A = torch.as_tensor(A, dtype=self.dtype, device=self.Gb[0].device)
        if w["correction"] == "mesh":
            D = (self.Gb[2] - self.Gb[3]).to(self.dtype)          # [T,b,K]
            num = (self.A * D).sum(1)
            den = (self.A * self.A).sum(1)
            self.corr_s = torch.where(den > 0, num / den.clamp_min(1e-300),
                                      torch.ones_like(num))
            self._quantize_alpha()

    # --- ADC full-scale calibration ----------------------------------------
    def begin_adc_fs_calibration(self):
        """Start recording the peak of every ADC input (per tile, column and
        branch). calibrate_adc_fs fits one layer at a time: every layer
        upstream is already frozen, so this layer sees the inputs it will see
        at test time, and its own ADC is bypassed while it is being fitted."""
        self.adc_fs = None
        self._adc_bypass = True
        self._fs_cal = [torch.zeros(self.T, self.K, dtype=self.dtype,
                                    device=self.Gb[0].device)
                        for _ in range(self.n_branch)]

    def end_adc_fs_calibration(self, headroom=1.0, granularity="tile"):
        """Freeze the full scale. 'layer' one reference for the whole layer, the
        cheapest hardware 'tile' one reference shared by all ADCs of a tile
        'bitline' one reference per ADC (per bitline in 'split', per column in
        'single'), set from that ADC's own peak"""
        if self._fs_cal is None:
            raise RuntimeError("end_adc_fs_calibration without begin")
        pk = [c * headroom for c in self._fs_cal]                  # [T,K] each
        if granularity == "bitline":
            fs = [c.clamp_min(1e-18).unsqueeze(2).clone() for c in pk]
        else:
            m = torch.stack(pk).amax(dim=(0, 2))                    # [T]
            if granularity == "layer":
                m = m.max().expand(self.T)
            elif granularity != "tile":
                raise ValueError(f"unknown granularity {granularity!r}")
            f = m.clamp_min(1e-18).reshape(self.T, 1, 1).clone()
            fs = [f] * self.n_branch
        self.adc_fs = fs
        self._fs_cal = None
        self._adc_bypass = False

    def set_deployment_state(self, at_deployment):
        """Swap the array between its deployed (t=0) and drifted
        conductances. Only the actual conductances move; the calibration
        constants and refresh gain are left as built. No-op without drift."""
        if self._t0 is None:
            return
        if at_deployment and self._drifted is None:
            self._drifted = (self.Gb[0], self.Gb[1])
            self.Gb[0], self.Gb[1] = self._t0
        elif not at_deployment and self._drifted is not None:
            self.Gb[0], self.Gb[1] = self._drifted
            self._drifted = None
        self.sum_gp = self.Gb[0].sum(1)
        self.sum_gn = self.Gb[1].sum(1)
        if self.wire is not None:
            self._build_wire()

    def forward(self, x):
        N = x.shape[0]
        cols = F.unfold(x.to(self.dtype), (self.kh, self.kw),
                        stride=self.stride, padding=self.padding)     # [N,M,L]
        L = cols.shape[-1]
        V = cols.permute(1, 0, 2).reshape(self.M, N * L)              # [M, N*L]
        if self.act_bits:
            if self.act_clip is not None:
                V = self.quantize_act(V)
            elif not _CALIBRATING:
                raise RuntimeError("activation clip not fitted: call "
                                   "prepare_adc() after convert_model()")
        P = V.shape[1]
        if self.Mpad != self.M:
            V = torch.cat([V, torch.zeros(self.Mpad - self.M, P,
                                          dtype=V.dtype, device=V.device)], 0)
        # There is no loop over K either. Columns share the wordlines but no
        # other node -- each has its own bitline pair and sense resistor -- so
        # the nodal solve is independent per column and slicing K changes
        # nothing. tile_k still sets ADC counts and area in hw_model; it has no
        # numerical role here.
        Vw = (self.vread * V).reshape(self.T, self.block, P)           # [T,b,P]
        Gp, Gn = self.Gb[0], self.Gb[1]

        if self.mode == "ideal":
            i = torch.bmm((self.Gb[2] - self.Gb[3]).transpose(1, 2), Vw)
        else:
            inv_rs = 1.0 / self.r_sense
            if self.sense == "single" and self.A is not None:
                # Full mesh with wire resistance: I = A^T V, v = I * Rs.
                v_bl = torch.bmm(self.A.transpose(1, 2), Vw) * self.r_sense
                branches = [v_bl]
            elif self.sense == "single":
                # KCL at the shared node: +V on positive cells, -V on negative
                # cells, one sense resistor. v = sum V(Gp-Gn)/(sum Gp+Gn + 1/Rs)
                v_bl = (torch.bmm((Gp - Gn).transpose(1, 2), Vw)
                        / (self.sum_gp + self.sum_gn + inv_rs).unsqueeze(2))
                branches = [v_bl]
            else:
                v_blp = torch.bmm(Gp.transpose(1, 2), Vw) / (self.sum_gp + inv_rs).unsqueeze(2)
                v_bln = torch.bmm(Gn.transpose(1, 2), Vw) / (self.sum_gn + inv_rs).unsqueeze(2)
                branches = [v_blp, v_bln]
            if self.adc_bits and self._adc_bypass:
                if self._fs_cal is not None:
                    peaks = [b.abs().amax(dim=2) for b in branches]
                    self._fs_cal = [torch.maximum(c, p)
                                    for c, p in zip(self._fs_cal, peaks)]
            elif self.adc_bits:
                # Full scale per tile, matching one converter per bitline of a
                # tile.
                #   adc_fs is None  -> "oracle": the range is the peak of the
                #                      CURRENT batch. A real chip cannot do
                #                      this, and the result depends on batch
                #                      (--adc-fs-mode oracle).
                #   adc_fs set      -> frozen full scale from calibrate_adc_fs,
                #                      fitted on held-out TRAINING images. Test
                #                      inputs above it clip, as on silicon.
                if self.adc_fs is None:
                    peaks = [b.abs().amax(dim=2) for b in branches]  # [T,K]
                    f = (torch.stack(peaks).amax(dim=(0, 2))
                         .clamp_min(1e-18).view(self.T, 1, 1))
                    fs = [f] * self.n_branch
                else:
                    fs = self.adc_fs
                branches = [quantize_adc(b, self.adc_bits, f)
                            for b, f in zip(branches, fs)]
            if self.sense == "single":
                i = branches[0] / self.r_sense
                if self.mode == "corrected":
                    i = i * (self.corr_s + self.alpha_shift).unsqueeze(2)
            else:
                i_p, i_n = branches[0] / self.r_sense, branches[1] / self.r_sense
                if self.mode == "corrected":
                    i_p = i_p * (self.corr_p + self.alpha_shift).unsqueeze(2)
                    i_n = i_n * (self.corr_n + self.alpha_shift).unsqueeze(2)
                i = i_p - i_n
        out = (i / (self.vread * G_LRS) * self.scale_b.unsqueeze(2)).sum(0)
        if self.refresh_gain is not None:
            out = out * self.refresh_gain.unsqueeze(1)
        oh = (x.shape[2] + 2 * self.padding[0] - self.kh) // self.stride[0] + 1
        ow = (x.shape[3] + 2 * self.padding[1] - self.kw) // self.stride[1] + 1
        y = out.reshape(self.K, N, L).permute(1, 0, 2).reshape(N, self.K, oh, ow)
        if self.bias is not None:
            y = y + self.bias.detach().to(self.dtype).view(1, -1, 1, 1)
        return y.float()


def convert_model(model, block, tile_k, r_sense, vread, scale_mode, device,
                  skip_first_last=True, mode="analog", verbose=True,
                  sigma=0.0, seed=0, calib_knows_actual=False,
                  adc_bits=0, adc_fs=None, dtype=torch.float32,
                 drift_t=0.0, nu_lrs=0.01, nu_hrs=0.05, nu_sigma=0.004,
                 recalibrate=False, timelaw=False):
    gen = (torch.Generator(device="cpu").manual_seed(seed)
           if (sigma > 0 or drift_t > 0) else None)
    convs = [n for n, m in model.named_modules() if isinstance(m, nn.Conv2d)]
    skip = {convs[0]} if (skip_first_last and convs) else set()
    n_conv = 0
    for name in convs:
        if name in skip:
            continue
        parts = name.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        old = getattr(parent, parts[-1])
        setattr(parent, parts[-1],
                AnalogConv2d(old, block, tile_k, r_sense, vread, scale_mode,
                             device, mode, sigma, gen, calib_knows_actual,
                             adc_bits, adc_fs, dtype, drift_t, nu_lrs, nu_hrs,
                             nu_sigma, recalibrate, timelaw))
        n_conv += 1
    if verbose:
        extra = (f", sigma={sigma:.0%} "
                 f"({'write-verified' if calib_knows_actual else 'blind'} calib)"
                 if sigma > 0 else "")
        if adc_bits:
            extra += f", {adc_bits}-bit ADC"
        if drift_t > 0:
            extra += (f", drift {fmt_time(drift_t)} "
                      f"({'recalibrated' if recalibrate else 'time-law alpha' if timelaw else 'stale constants'})")
        print(f"  {n_conv} conv layers in '{mode}' mode{extra}, "
              f"{sorted(skip) if skip else 'none'} kept full precision")
    return model


def adc_layers(model):
    """AnalogConv2d layers that actually pass through an ADC."""
    return [m for m in model.modules()
            if isinstance(m, AnalogConv2d) and m.adc_bits and m.mode != "ideal"]


class _StopForward(Exception):
    pass


def act_layers(model):
    """AnalogConv2d layers with a quantized activation DAC (any mode)."""
    return [m for m in model.modules()
            if isinstance(m, AnalogConv2d) and m.act_bits]


@torch.no_grad()
def calibrate_layers(model, loader, device, headroom=1.0, granularity="tile",
                     at_deployment=False, fit_adc=True):
    """Fit and freeze every activation clip and ADC full scale from `loader`."""
    global _CALIBRATING
    adc = adc_layers(model) if fit_adc else []
    act = act_layers(model)
    todo = {id(m) for m in adc} | {id(m) for m in act}
    allm = [m for m in model.modules()
            if isinstance(m, AnalogConv2d) and id(m) in todo]
    if not allm:
        return 0
    _CALIBRATING = True
    try:
        if at_deployment:
            for m in adc:
                m.set_deployment_state(True)
        # Execution order, from one batch with every ADC bypassed and every
        # activation DAC transparent.
        order = []
        hooks = [m.register_forward_pre_hook(lambda mod, inp: order.append(mod))
                 for m in allm]
        for m in adc:
            m._adc_bypass = True
        for m in act:
            m.act_clip = None
        x0, _ = next(iter(loader))
        model(x0.to(device))
        for h in hooks:
            h.remove()
        seen = set()
        order = [m for m in order if not (id(m) in seen or seen.add(id(m)))]
        if len(order) != len(allm):
            raise RuntimeError("some analog layers did not run during calibration")

        def run(hook_fn, pre, m):
            h = (m.register_forward_pre_hook(hook_fn) if pre
                 else m.register_forward_hook(hook_fn))
            try:
                for x, _ in loader:
                    try:
                        model(x.to(device))
                    except _StopForward:
                        pass
            finally:
                h.remove()

        def take_input(mod, inp):
            mod.record_act(inp[0])
            raise _StopForward

        def stop_after(mod, inp, out):
            raise _StopForward

        adc_ids = {id(m) for m in adc}
        for m in order:
            if m.act_bits:
                m.begin_act_calibration()
                run(take_input, True, m)
                m.end_act_calibration()
            if id(m) in adc_ids:
                m.begin_adc_fs_calibration()
                run(stop_after, False, m)
                m.end_adc_fs_calibration(headroom, granularity)
        if at_deployment:
            for m in adc:
                m.set_deployment_state(False)
    finally:
        _CALIBRATING = False
    return len(order)


def calibrate_adc_fs(model, loader, device, headroom=1.0, granularity="tile",
                     at_deployment=False):
    """Fit and freeze every ADC full scale (and activation clip) from
    `loader`. Kept for callers of the earlier API; see calibrate_layers."""
    return calibrate_layers(model, loader, device, headroom, granularity,
                            at_deployment, fit_adc=True)


def get_adc_fs(model):
    return [[f.clone() for f in m.adc_fs] for m in adc_layers(model)]


def set_adc_fs(model, fs_list):
    layers = adc_layers(model)
    if len(layers) != len(fs_list):
        raise ValueError(f"{len(fs_list)} full scales for {len(layers)} layers")
    for m, fs in zip(layers, fs_list):
        m.adc_fs = [f.clone() for f in fs]


_CALIB_LOADERS = {}


def prepare_adc(model, args, device, at_deployment=False):
    """Apply the --adc-fs-mode policy to a converted model. Call it after
    convert_model and before top1."""
    fit_adc = (getattr(args, "adc_fs_mode", "oracle") != "oracle"
               and bool(adc_layers(model)))
    if not fit_adc and not act_layers(model):
        return
    key = (args.data_dir, args.adc_fs_calib_images, args.batch_size, args.dataset)
    if key not in _CALIB_LOADERS:
        _CALIB_LOADERS[key] = calib_loader(args.data_dir, args.adc_fs_calib_images,
                                           args.batch_size, args.dataset)
    calibrate_layers(model, _CALIB_LOADERS[key], device, args.adc_fs_headroom,
                     args.adc_fs_granularity, at_deployment=at_deployment,
                     fit_adc=fit_adc)


def adc_sweep(ckpt, block, args, device):
    """ADC resolution against tile height -- the interaction that decides
    whether the tall-tile efficiency win is real."""
    loader, n = cifar_loader(args.data_dir, args.max_images, args.batch_size,
                             args.dataset)
    bits = [int(b) for b in args.adc_sweep.split(",")]
    print(f"\n=== ADC sweep: {ckpt}, B={block}, {n} images, "
          f"full scale: {args.adc_fs_mode} ===")
    rows = []
    for nb in bits + [0]:
        m = build_model(ckpt, args.num_classes, device)
        convert_model(m, block, args.tile_k, args.r_sense, args.vread,
                      args.scale_mode, device,
                      skip_first_last=not args.no_skip_first_last,
                      mode="corrected", verbose=False, adc_bits=nb,
                      dtype=DTYPE[args.dtype])
        prepare_adc(m, args, device)
        acc = top1(m, loader, device)
        del m
        label = f"{nb}-bit" if nb else "exact (no ADC)"
        print(f"  {label:>14}: {acc:6.2f}%")
        rows.append(dict(block_size=block, adc_bits=nb, acc_corrected=acc))
    return rows


def drift_sweep(ckpt, block, args, device):
    """Does a compile-time calibration go stale?"""
    loader, n = cifar_loader(args.data_dir, args.max_images, args.batch_size,
                             args.dataset)
    times = [float(t) for t in args.drift.split(",")]
    print(f"\n=== drift sweep: {ckpt}, B={block}, {n} images, "
          f"nu_LRS={args.nu_lrs} nu_HRS={args.nu_hrs} sigma_nu={args.nu_sigma}, "
          f"{args.drift_seeds} seed(s) ===")

    base = build_model(ckpt, args.num_classes, device)
    convert_model(base, block, args.tile_k, args.r_sense, args.vread,
                  args.scale_mode, device,
                  skip_first_last=not args.no_skip_first_last, mode="ideal",
                  verbose=False, adc_bits=args.adc_bits,
                  dtype=DTYPE[args.dtype])
    prepare_adc(base, args, device)       # activation clips, if any
    acc_ideal = top1(base, loader, device)
    del base
    print(f"  FP2 digital-exact ceiling: {acc_ideal:.2f}%")

    rows = []
    for t in times:
        acc = {}
        policies = {"raw": ("analog", False, False),
                    "stale": ("corrected", False, False),
                    "recalib": ("corrected", True, False),
                    "timelaw": ("corrected", False, True)}
        for label in args.drift_modes.split(","):
            mode, recal, tl = policies[label]
            runs = []
            for s in range(args.drift_seeds):
                m = build_model(ckpt, args.num_classes, device)
                convert_model(m, block, args.tile_k, args.r_sense, args.vread,
                              args.scale_mode, device,
                              skip_first_last=not args.no_skip_first_last,
                              mode=mode, verbose=False, sigma=args.drift_sigma,
                              seed=3000 * s + 11, adc_bits=args.adc_bits,
                              dtype=DTYPE[args.dtype], drift_t=t,
                              nu_lrs=args.nu_lrs, nu_hrs=args.nu_hrs,
                              nu_sigma=args.nu_sigma, recalibrate=recal,
                              timelaw=tl)
                # ADC references: set at deployment and left alone, unless the
                # field refresh (recal) re-ranges them with the constants.
                prepare_adc(m, args, device, at_deployment=not recal)
                runs.append(top1(m, loader, device))
                del m
            acc[label] = float(np.mean(runs))
            if len(runs) > 1:
                acc[label + "_sd"] = float(np.std(runs))
        rows.append(dict(block_size=block, t_seconds=t, t_label=fmt_time(t),
                         acc_ideal=acc_ideal, **acc))
        print(f"  t={fmt_time(t):>6}  "
              + "   ".join(f"{k} {acc[k]:6.2f}%" for k in policies if k in acc)
              + f"   (ceiling {acc_ideal:.2f}%)")
    return rows


def variability_sweep(ckpt, block, args, device):
    """The experiment that decides whether the gain calibration is a real
    contribution or an artifact of a noiseless model."""
    loader, n = cifar_loader(args.data_dir, args.max_images, args.batch_size,
                             args.dataset)
    sigmas = [float(s) for s in args.variability.split(",")]
    print(f"\n=== variability sweep: {ckpt}, B={block}, {n} images, "
          f"{args.variability_seeds} seed(s) per point ===")

    # "measured" (alias "wverify", its old name): alpha computed from the
    # conductances read back from the programmed chip.
    modes = [{"wverify": "measured"}.get(x.strip(), x.strip())
             for x in args.variability_modes.split(",")]
    rows = []
    for sigma in sigmas:
        acc = {}
        for label, mode, knows in (("raw", "analog", False),
                                   ("blind", "corrected", False),
                                   ("measured", "corrected", True)):
            if label not in modes:
                continue
            if sigma == 0 and label == "measured" and "blind" in acc:
                acc[label] = acc.get("blind")     # identical at sigma=0
                continue
            runs = []
            for s in range(args.variability_seeds):
                t0 = time.time()
                m = build_model(ckpt, args.num_classes, device)
                convert_model(m, block, args.tile_k, args.r_sense, args.vread,
                              args.scale_mode, device,
                              skip_first_last=not args.no_skip_first_last,
                              mode=mode, verbose=False, sigma=sigma,
                              seed=1000 * s + 7, calib_knows_actual=knows,
                              adc_bits=args.adc_bits, dtype=DTYPE[args.dtype])
                prepare_adc(m, args, device)
                runs.append(top1(m, loader, device))
                print(f"    sigma={sigma:.0%} {label:7s} seed {s}: {runs[-1]:.2f}%  "
                      f"({time.time() - t0:.0f}s)", flush=True)
                del m
            acc[label] = float(np.mean(runs))
            acc[label + "_sd"] = float(np.std(runs)) if len(runs) > 1 else 0.0
        rows.append(dict(block_size=block, sigma=sigma,
                         n_seeds=args.variability_seeds, **acc))
        g = lambda k: acc.get(k, float("nan"))
        print(f"  sigma={sigma:5.1%}  raw {g('raw'):6.2f}%   "
              f"blind-calib {g('blind'):6.2f} +/- {g('blind_sd'):.2f}%   "
              f"measured-alpha {g('measured'):6.2f} +/- {g('measured_sd'):.2f}%")
    return rows


# =============================================================================
def build_model(ckpt, num_classes, device):
    import torchvision.models as tv
    m = tv.resnet18(weights=None, num_classes=num_classes)
    m.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    sd = torch.load(ckpt, map_location="cpu")
    sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
    missing, unexpected = m.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print(f"  [warn] {len(missing)} missing / {len(unexpected)} unexpected keys",
              file=sys.stderr)
    return m.eval().to(device)


DATASETS = {
    # name: (torchvision class, mean, std, num_classes)
    "cifar10":  ("CIFAR10",  (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616), 10),
    "cifar100": ("CIFAR100", (0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762), 100),
}


def cifar_loader(data_dir, max_images, batch, dataset="cifar10"):
    """Test-set loader. Normalisation constants are per-dataset and must match
    what qat_finetune_fp2.py trained with, or every accuracy number shifts by
    a few points for no visible reason."""
    if dataset not in DATASETS:
        raise SystemExit(f"unknown --dataset {dataset!r}; known: {sorted(DATASETS)}")
    cls_name, mean, std, _ = DATASETS[dataset]
    tfm = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    ds_cls = getattr(torchvision.datasets, cls_name)
    try:
        ds = ds_cls(data_dir, train=False, transform=tfm, download=False)
    except Exception as e:
        raise SystemExit(f"Could not load {dataset} from {data_dir!r}: {e}\n"
                         f"Download it once via qat_finetune_fp2.py --download, "
                         f"or point --data-dir at the directory that has it.")
    if max_images and max_images < len(ds):
        # Stride, do not truncate: the test sets are class-ordered in places, so
        # taking the first N would sample only a few classes.
        idx = list(range(0, len(ds), max(len(ds) // max_images, 1)))[:max_images]
        ds = torch.utils.data.Subset(ds, idx)
    return torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False), len(ds)


def calib_loader(data_dir, n_images, batch, dataset="cifar10"):
    """Images that set the ADC full scale. TRAINING split with the test-time
    transform, so no test image ever influences a converter reference."""
    if dataset not in DATASETS:
        raise SystemExit(f"unknown --dataset {dataset!r}; known: {sorted(DATASETS)}")
    cls_name, mean, std, _ = DATASETS[dataset]
    tfm = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    ds_cls = getattr(torchvision.datasets, cls_name)
    try:
        ds = ds_cls(data_dir, train=True, transform=tfm, download=False)
    except Exception as e:
        raise SystemExit(f"Could not load the {dataset} TRAINING split from "
                         f"{data_dir!r} for ADC calibration: {e}\n"
                         f"Use --adc-fs-mode oracle to skip calibration.")
    if n_images and n_images < len(ds):
        idx = list(range(0, len(ds), max(len(ds) // n_images, 1)))[:n_images]
        ds = torch.utils.data.Subset(ds, idx)
    return torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False)


@torch.no_grad()
def top1(model, loader, device):
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += int((model(x).argmax(1) == y).sum())
        total += y.numel()
    return 100.0 * correct / total if total else float("nan")


def eval_one(ckpt, block, args, device):
    """Three accuracies on identical weights and identical images."""
    print(f"\n--- {ckpt}  block=tile_m={block} ---")
    loader, n = cifar_loader(args.data_dir, args.max_images, args.batch_size,
                             args.dataset)
    print(f"  {n} test images")

    row = dict(checkpoint=ckpt, block_size=block, n_images=n)
    modes = [("ideal", "FP2 digital-exact (baseline)"),
             ("analog", "ANALOG raw readout")]
    if not args.no_gain_correct:
        modes.append(("corrected", "ANALOG + per-column gain calibration"))

    for mode, label in modes:
        m = build_model(ckpt, args.num_classes, device)
        convert_model(m, block, args.tile_k, args.r_sense, args.vread,
                      args.scale_mode, device,
                      skip_first_last=not args.no_skip_first_last, mode=mode,
                      adc_bits=args.adc_bits, dtype=DTYPE[args.dtype])
        prepare_adc(m, args, device)
        t0 = time.time()
        acc = top1(m, loader, device)
        print(f"  {label:<38}: {acc:6.2f}%  ({time.time()-t0:.0f}s)")
        row[f"acc_{mode}"] = acc
        del m

    row["analog_cost_pts"] = row["acc_analog"] - row["acc_ideal"]
    print(f"  {'raw analog cost':<38}: {row['analog_cost_pts']:+6.2f} pts")
    if "acc_corrected" in row:
        row["corrected_cost_pts"] = row["acc_corrected"] - row["acc_ideal"]
        row["recovered_pts"] = row["acc_corrected"] - row["acc_analog"]
        print(f"  {'after gain calibration':<38}: "
              f"{row['corrected_cost_pts']:+6.2f} pts "
              f"(recovered {row['recovered_pts']:+.2f})")
    return row


# =============================================================================
def self_test():
    print("=== analog_eval self-test ===\n")
    if not TORCH_OK:
        print("torch required", file=sys.stderr)
        return 1
    ok = True
    torch.manual_seed(0)

    print("[1] Vectorised solve == crossbar_array_test.golden_array_matmul")
    worst = 0.0
    for trial, (M, K, P) in enumerate([(8, 4, 3), (32, 16, 5), (17, 7, 2), (64, 8, 4)]):
        Wq = torch.tensor(np.random.choice(cb.FP2_LEVELS, size=(M, K)), dtype=torch.float64)
        V = torch.tensor(np.random.uniform(-1, 1, size=(M, P)), dtype=torch.float64)
        got = analog_matmul(Wq, V, 20.0, 0.1)
        for p in range(P):
            ref = cb.golden_array_matmul(Wq.tolist(), V[:, p].tolist(), 20.0, 0.1)
            for k in range(K):
                den = abs(ref[k]) if abs(ref[k]) > 1e-18 else 1.0
                worst = max(worst, abs(float(got[k, p]) - ref[k]) / den)
        print(f"    M={M:3d} K={K:2d} P={P}: worst relative diff {worst:.3e}")
    ok &= worst < 1e-12
    print(f"    machine-precision agreement: {worst < 1e-12}")

    print("\n[1b] Gain calibration recovers the ideal MAC exactly")
    worst_corr, worst_atten = 0.0, 1.0
    for (M, K, P) in [(32, 16, 4), (128, 16, 4), (256, 16, 4)]:
        Wq = torch.tensor(np.random.choice(cb.FP2_LEVELS, size=(M, K)), dtype=torch.float64)
        V = torch.tensor(np.random.uniform(-1, 1, size=(M, P)), dtype=torch.float64)
        ideal = analog_matmul(Wq, V, 20.0, 0.1, "ideal")
        raw = analog_matmul(Wq, V, 20.0, 0.1, "analog")
        corr = analog_matmul(Wq, V, 20.0, 0.1, "corrected")
        den = ideal.abs().sum()
        e_raw = float((raw - ideal).abs().sum() / den)
        e_cor = float((corr - ideal).abs().sum() / den)
        atten = float((raw.abs().sum() / den))
        worst_corr = max(worst_corr, e_cor)
        worst_atten = min(worst_atten, atten)
        print(f"    M={M:4d}: raw error {100*e_raw:6.2f}%  (readout retains "
              f"{100*atten:5.1f}% of ideal magnitude)   after calibration "
              f"{100*e_cor:.2e}%")
    print(f"    calibration is exact to machine precision: {worst_corr < 1e-12}")
    print(f"    attenuation worsens with column height, as the 1/(1+Rs*G) term "
          f"predicts")
    ok &= worst_corr < 1e-12
    ok &= worst_atten < 0.95   # there must BE a meaningful loading error to correct

    print("\n[1c] Dropping the K-tiling loop changes nothing")
    # Columns share wordlines but no other node, so slicing K must be a no-op.
    M, K, P = 64, 48, 6
    Wq = torch.tensor(np.random.choice(cb.FP2_LEVELS, size=(M, K)), dtype=torch.float64)
    V = torch.tensor(np.random.uniform(-1, 1, size=(M, P)), dtype=torch.float64)
    Rp, Rn = fp2_resistances(Wq)
    Gfull = (1/Rp, 1/Rn, 1/Rp, 1/Rn)
    for md in ("analog", "corrected", "ideal"):
        full = analog_matmul_G(Gfull, V, 20.0, 0.1, md)
        tiled = torch.zeros_like(full)
        for k0 in range(0, K, 16):
            k1 = min(k0 + 16, K)
            Gt = tuple(g[:, k0:k1] for g in Gfull)
            tiled[k0:k1] = analog_matmul_G(Gt, V, 20.0, 0.1, md)
        d = float((full - tiled).abs().max())
        print(f"    mode={md:9s} max |full - K-tiled| = {d:.3e}")
        ok &= d == 0.0

    print("\n[1d] float32 is accurate enough to replace float64")
    M, K, P = 128, 64, 8
    Wq64 = torch.tensor(np.random.choice(cb.FP2_LEVELS, size=(M, K)), dtype=torch.float64)
    V64 = torch.tensor(np.random.uniform(-1, 1, size=(M, P)), dtype=torch.float64)
    for md in ("analog", "corrected"):
        Rp, Rn = fp2_resistances(Wq64)
        r64 = analog_matmul_G((1/Rp, 1/Rn, 1/Rp, 1/Rn), V64, 20.0, 0.1, md)
        Wq32, V32 = Wq64.float(), V64.float()
        Rp3, Rn3 = fp2_resistances(Wq32)
        r32 = analog_matmul_G((1/Rp3, 1/Rn3, 1/Rp3, 1/Rn3), V32, 20.0, 0.1, md)
        rel = float((r32.double() - r64).abs().sum() / r64.abs().sum())
        print(f"    mode={md:9s} float32 vs float64 relative diff = {rel:.2e}")
        ok &= rel < 1e-5
    print("    (the quantization effects under study are O(1e-1); this is O(1e-7))")

    print("\n[1e] Batched-tile forward == per-tile loop, incl. partial tiles")
    # The speedup rests on this. M=576 with block=128 gives 4.5 tiles, so the
    # zero-padded partial tile is exercised, not just the divisible case.
    for (Min, blk) in ((512, 128), (576, 128), (100, 32)):
        conv = nn.Conv2d(Min // 9, 8, 3, padding=1, bias=False).double()
        x = torch.randn(2, Min // 9, 5, 5, dtype=torch.float64)
        for md in ("analog", "corrected", "ideal"):
            ac = AnalogConv2d(conv, blk, 16, 20.0, 0.1, "e8m0",
                              torch.device("cpu"), md, dtype=torch.float64)
            y_bat = ac(x)
            # reference: explicit loop over m-tiles through analog_matmul_G
            cols = F.unfold(x, (3, 3), stride=1, padding=1)
            L = cols.shape[-1]
            V = cols.permute(1, 0, 2).reshape(ac.M, 2 * L)
            ref = torch.zeros(ac.K, 2 * L, dtype=torch.float64)
            for bi, (m0, m1) in enumerate(ac.m_ranges):
                Gt = tuple(g[m0:m1] for g in ac.G)
                ii = analog_matmul_G(Gt, V[m0:m1], 20.0, 0.1, md)
                ref += ii / (0.1 * G_LRS) * ac.scale[bi].unsqueeze(1)
            ref = ref.reshape(ac.K, 2, L).permute(1, 0, 2).reshape(2, ac.K, 5, 5).float()
            d = float((y_bat - ref).abs().max() / ref.abs().max().clamp_min(1e-30))
            tag = "partial" if ac.Mpad != ac.M else "exact  "
            print(f"    M={ac.M:4d} block={blk:3d} ({ac.T} tiles, {tag}) "
                  f"mode={md:9s} rel diff {d:.2e}")
            ok &= d < 1e-6

    print("\n[1f] Drift model behaves like a power law, and disperses")
    g = torch.cat([torch.full((4000,), 1.0 / R_LRS, dtype=torch.float64),
                   torch.full((4000,), 1.0 / R_HRS, dtype=torch.float64)])
    gen = torch.Generator(device="cpu").manual_seed(0)
    prev_lrs = prev_disp = None
    for t in (1.0, 3600.0, 86400.0, 2592000.0, 31536000.0):
        d = apply_drift(g, t, 0.01, 0.05, 0.004, gen)
        lrs = float(d[:4000].mean() / (1.0 / R_LRS))
        hrs = float(d[4000:].mean() / (1.0 / R_HRS))
        disp = float(d[:4000].std() / d[:4000].mean())
        print(f"    t={fmt_time(t):>6}  LRS retains {100*lrs:6.2f}%   "
              f"HRS retains {100*hrs:6.2f}%   LRS spread {100*disp:5.2f}%")
        if prev_lrs is not None:
            ok &= lrs <= prev_lrs + 1e-9      # monotone decay
            ok &= disp >= prev_disp - 1e-9    # dispersion grows
        prev_lrs, prev_disp = lrs, disp
    ok &= hrs < lrs   # HRS must relax faster than LRS
    print(f"    monotone decay, growing dispersion, HRS faster than LRS: {ok}")

    print("\n[1g] At t = t_ref drift is exactly a no-op")
    g0 = torch.rand(500, dtype=torch.float64) * 1e-3
    same = apply_drift(g0, 1.0, 0.01, 0.05, 0.004, gen)
    print(f"    max |G(t_ref) - G(0)| = {float((same - g0).abs().max()):.3e}")
    ok &= float((same - g0).abs().max()) == 0.0

    print("\n[1h] Only the DISPERSED part of drift is irreducible")
    M, K, P = 128, 32, 8
    Wq = torch.tensor(np.random.choice(cb.FP2_LEVELS, size=(M, K)), dtype=torch.float64)
    V = torch.tensor(np.random.uniform(-1, 1, size=(M, P)), dtype=torch.float64)
    Rp, Rn = fp2_resistances(Wq)
    Gp0, Gn0 = 1 / Rp, 1 / Rn
    ideal = analog_matmul_G((Gp0, Gn0, Gp0, Gn0), V, 20.0, 0.1, "ideal")
    err = lambda x: 100.0 * float((x - ideal).abs().sum() / ideal.abs().sum())
    print(f"    {'sigma_nu':>9}{'stale':>10}{'loading only':>15}{'+refresh gain':>15}")
    prev = None
    for nusig in (0.0, 0.002, 0.004, 0.01):
        gp = apply_drift(Gp0, 31536000.0, 0.01, 0.05, nusig, gen)
        gn = apply_drift(Gn0, 31536000.0, 0.01, 0.05, nusig, gen)
        stale = analog_matmul_G((gp, gn, Gp0, Gn0), V, 20.0, 0.1, "corrected")
        recal = analog_matmul_G((gp, gn, gp, gn), V, 20.0, 0.1, "corrected")
        Dn, Da = Gp0 - Gn0, gp - gn
        alpha = (Dn * Da).sum(0) / (Da * Da).sum(0).clamp_min(1e-30)
        full = recal * alpha.unsqueeze(1)
        print(f"    {nusig:>9.3f}{err(stale):>9.2f}%{err(recal):>14.2f}%"
              f"{err(full):>14.2f}%")
        if nusig == 0.0:
            # a perfectly uniform drift must be almost entirely removable
            ok &= err(full) < 0.5
        if prev is not None:
            ok &= err(full) >= prev - 1e-9   # residual grows with dispersion
        prev = err(full)
    print("    Recalibrating the loading constant ALONE is worse than leaving it")
    print("    stale: drift shrinks the weights, and that scale error dominates.")
    print("    Folding a per-column gain into the block scale removes it. What")
    print("    remains is exactly the cell-to-cell dispersion in nu.")

    print("\n[2] Degenerate tiles")
    Wz = torch.zeros(16, 4, dtype=torch.float64)
    V = torch.rand(16, 3, dtype=torch.float64)
    z = analog_matmul(Wz, V, 20.0, 0.1)
    print(f"    all-zero weights -> max |I| = {float(z.abs().max()):.3e} A (must be ~0)")
    ok &= float(z.abs().max()) < 1e-18
    Wq = torch.tensor(np.random.choice(cb.FP2_LEVELS, size=(16, 4)), dtype=torch.float64)
    z2 = analog_matmul(Wq, torch.zeros(16, 3, dtype=torch.float64), 20.0, 0.1)
    print(f"    zero activations -> max |I| = {float(z2.abs().max()):.3e} A (must be 0)")
    ok &= float(z2.abs().max()) == 0.0

    print("\n[3] Resistance mapping matches decompose_differential")
    lv = torch.tensor([[-1.0, -0.5, 0.0, 0.5, 1.0]], dtype=torch.float64)
    Rp, Rn = fp2_resistances(lv)
    bad = 0
    for j, w in enumerate([-1.0, -0.5, 0.0, 0.5, 1.0]):
        _, _, rp_ref, rn_ref = cb.decompose_differential(w)
        if abs(float(Rp[0, j]) - rp_ref) > 1e-9 or abs(float(Rn[0, j]) - rn_ref) > 1e-9:
            bad += 1
        print(f"    w={w:+.1f}: Rp {float(Rp[0,j]):9.1f} (ref {rp_ref:9.1f})  "
              f"Rn {float(Rn[0,j]):9.1f} (ref {rn_ref:9.1f})")
    ok &= bad == 0

    print("\n[4] Block quantization partitions like weight_scale_factor")
    W = torch.randn(100, 6, dtype=torch.float64) * 0.05   # 100 = 3 full + 4 remainder
    Wq, s = quantize_blocks(W, 32, "e8m0")
    print(f"    M=100 block=32 -> scale shape {tuple(s.shape)} (expect (4, 6))")
    print(f"    unique levels: {sorted(set(Wq.flatten().tolist()))}")
    ok &= tuple(s.shape) == (4, 6)
    ok &= set(Wq.flatten().tolist()) <= {-1.0, -0.5, 0.0, 0.5, 1.0}
    ratio = (W[:96].reshape(3, 32, 6) / s[:3].unsqueeze(1)).abs().max()
    print(f"    max |w/scale| in full blocks = {float(ratio):.6f} (must be <= 1)")
    ok &= float(ratio) <= 1.0 + 1e-9

    print("\n[5] AnalogConv2d reproduces a hand-tiled reference")
    conv = nn.Conv2d(4, 6, 3, padding=1, bias=False).double()
    x = torch.randn(2, 4, 5, 5, dtype=torch.float64)
    ac = AnalogConv2d(conv, block=8, tile_k=3, r_sense=20.0, vread=0.1,
                      scale_mode="e8m0", device=torch.device("cpu"))
    y = ac(x)
    print(f"    output shape {tuple(y.shape)} (expect (2, 6, 5, 5))")
    ok &= tuple(y.shape) == (2, 6, 5, 5)
    ok &= torch.isfinite(y).all().item()
    # a crossbar output must differ from the exact FP32 conv, or nothing is happening
    y_fp32 = conv(x).float()
    rel = float((y - y_fp32).abs().sum() / y_fp32.abs().sum())
    print(f"    relative difference vs exact FP32 conv: {100*rel:.2f}% "
          f"(nonzero => the crossbar is actually in the path)")
    ok &= 0.001 < rel < 2.0

    print("\n[6] Frozen ADC full scale (calibrate_adc_fs)")
    torch.manual_seed(1)
    conv = nn.Conv2d(4, 6, 3, padding=1, bias=False).double()
    x = torch.rand(2, 4, 5, 5, dtype=torch.float64)
    ac = AnalogConv2d(conv, block=8, tile_k=3, r_sense=20.0, vread=0.1,
                      scale_mode="e8m0", device=torch.device("cpu"),
                      mode="corrected", adc_bits=6, dtype=torch.float64)
    y_oracle = ac(x)                                  # adc_fs None -> batch peak
    ac.begin_adc_fs_calibration(); ac(x); ac.end_adc_fs_calibration()
    shape_ok = all(tuple(f.shape) == (ac.T, 1, 1) for f in ac.adc_fs)
    same = torch.equal(ac(x), y_oracle)
    print(f"    fs shape {tuple(ac.adc_fs[0].shape)} x{len(ac.adc_fs)} branches "
          f"(expect ({ac.T}, 1, 1) x2); calibrated on the same batch == oracle: {same}")
    ok &= shape_ok and same
    fs0 = [f.clone() for f in ac.adc_fs]
    y_big = ac(3.0 * x)                               # must clip, not re-range
    frozen = all(torch.equal(a, b) for a, b in zip(ac.adc_fs, fs0))
    clipped = not torch.allclose(y_big, 3.0 * y_oracle)
    print(f"    full scale frozen on new input: {frozen}; 3x input clips: {clipped}")
    ok &= frozen and clipped
    ac.begin_adc_fs_calibration(); ac(x); ac.end_adc_fs_calibration(granularity="layer")
    one_ref = bool(all((f == ac.adc_fs[0].max()).all() for f in ac.adc_fs))
    print(f"    granularity='layer' gives one reference per layer: {one_ref}")
    ok &= one_ref
    ac.begin_adc_fs_calibration(); ac(x); ac.end_adc_fs_calibration(granularity="tile")
    fs_tile = ac.adc_fs[0].clone()
    ac.begin_adc_fs_calibration(); ac(x); ac.end_adc_fs_calibration(granularity="bitline")
    bl_shape = all(tuple(f.shape) == (ac.T, ac.K, 1) for f in ac.adc_fs)
    bl_below = all(bool((f <= fs_tile + 1e-15).all()) for f in ac.adc_fs)
    err_tile, err_bl = [], []
    ref = AnalogConv2d(conv, block=8, tile_k=3, r_sense=20.0, vread=0.1,
                       scale_mode="e8m0", device=torch.device("cpu"),
                       mode="ideal", dtype=torch.float64)(x)
    y_bl = ac(x)
    ac.begin_adc_fs_calibration(); ac(x); ac.end_adc_fs_calibration(granularity="tile")
    y_tile = ac(x)
    e_bl = float((y_bl - ref).abs().mean()); e_tile = float((y_tile - ref).abs().mean())
    print(f"    granularity='bitline': shape (T,K,1) {bl_shape}, never above the "
          f"tile reference {bl_below}; error {e_bl:.3e} vs tile {e_tile:.3e}")
    ok &= bl_shape and bl_below and e_bl <= e_tile * 1.0001

    print("\n[7] Drifted array can be ranged from its deployed (t=0) state")
    gen = torch.Generator(device="cpu").manual_seed(3)
    ad = AnalogConv2d(conv, block=8, tile_k=3, r_sense=20.0, vread=0.1,
                      scale_mode="e8m0", device=torch.device("cpu"),
                      mode="corrected", gen=gen, adc_bits=6,
                      dtype=torch.float64, drift_t=3.15e7, nu_sigma=0.004)
    s_drift = ad.sum_gp.clone()
    ad.set_deployment_state(True)
    moved = not torch.allclose(ad.sum_gp, s_drift)
    ad.set_deployment_state(False)
    back = torch.equal(ad.sum_gp, s_drift)
    print(f"    t=0 conductances differ from drifted: {moved}; restored: {back}")
    ok &= moved and back

    print("\n[8] Sign-weighted single-ADC readout ('single')")
    configure(sense="single")
    try:
        sc = AnalogConv2d(conv, block=8, tile_k=3, r_sense=20.0, vread=0.1,
                          scale_mode="e8m0", device=torch.device("cpu"),
                          mode="corrected", adc_bits=0, dtype=torch.float64)
        sr = AnalogConv2d(conv, block=8, tile_k=3, r_sense=20.0, vread=0.1,
                          scale_mode="e8m0", device=torch.device("cpu"),
                          mode="analog", adc_bits=0, dtype=torch.float64)
        y_sc, y_sr = sc(x), sr(x)
        one_branch = sc.n_branch == 1
    finally:
        configure()
    exact = float((y_sc - ref).abs().max() / ref.abs().max())
    raw_off = float((y_sr - ref).abs().max() / ref.abs().max())
    print(f"    one ADC branch: {one_branch}; corrected vs ideal {exact:.2e} "
          f"(exact); uncorrected vs ideal {raw_off:.2e} (attenuated)")
    ok &= one_branch and exact < 1e-9 and raw_off > 1e-3

    print("\n[9] configure(r_scale): ideal output unchanged, raw loading drops")
    configure(r_scale=100.0)
    try:
        hi = AnalogConv2d(conv, block=8, tile_k=3, r_sense=20.0, vread=0.1,
                          scale_mode="e8m0", device=torch.device("cpu"),
                          mode="ideal", dtype=torch.float64)(x)
        hr = AnalogConv2d(conv, block=8, tile_k=3, r_sense=20.0, vread=0.1,
                          scale_mode="e8m0", device=torch.device("cpu"),
                          mode="analog", dtype=torch.float64)(x)
    finally:
        configure()
    lo_r = AnalogConv2d(conv, block=8, tile_k=3, r_sense=20.0, vread=0.1,
                        scale_mode="e8m0", device=torch.device("cpu"),
                        mode="analog", dtype=torch.float64)(x)
    inv = float((hi - ref).abs().max() / ref.abs().max())
    e_hi = float((hr - ref).abs().mean()); e_lo = float((lo_r - ref).abs().mean())
    print(f"    ideal output at 100x resistance vs 1x: {inv:.2e}; raw error "
          f"{e_hi:.3e} at 100x vs {e_lo:.3e} at 1x")
    ok &= inv < 1e-9 and e_hi < e_lo

    print("\n[10] calibrate_adc_fs does not depend on the batch size")
    torch.manual_seed(5)
    c1 = nn.Conv2d(3, 8, 3, padding=1, bias=False).double()
    c2 = nn.Conv2d(8, 8, 3, padding=1, bias=False).double()
    c3 = nn.Conv2d(8, 6, 3, padding=1, bias=False).double()
    xs = torch.rand(24, 3, 6, 6, dtype=torch.float64)
    def net():
        mk = lambda c: AnalogConv2d(c, block=8, tile_k=4, r_sense=20.0,
                                    vread=0.1, scale_mode="e8m0",
                                    device=torch.device("cpu"),
                                    mode="corrected", adc_bits=6,
                                    dtype=torch.float64)
        return nn.Sequential(mk(c1), nn.ReLU(), mk(c2), nn.ReLU(), mk(c3)).eval()
    fits = []
    for bs in (1, 5, 24):
        nt = net()
        ld = [(xs[i:i + bs], None) for i in range(0, len(xs), bs)]
        calibrate_adc_fs(nt, ld, torch.device("cpu"))
        fits.append([f.clone() for m in adc_layers(nt) for f in m.adc_fs])
    worst = max(float(((a - b).abs() / b.abs()).max())
                for other in fits[1:] for a, b in zip(fits[0], other))
    # Layer 1 sees raw images, so its fit must equal its bypassed peak over all
    # 24 images in one pass.
    nt = net(); l1 = adc_layers(nt)[0]
    l1.begin_adc_fs_calibration(); l1(xs); l1.end_adc_fs_calibration()
    l1_ok = torch.allclose(l1.adc_fs[0], fits[0][0], rtol=1e-12)
    # Deployment consistency: layer 2 fitted with layer 1 frozen equals the
    # peak of layer 2 when the whole net runs at test time with only layer 2
    # bypassed.
    nt = net(); ls = adc_layers(nt)
    ld = [(xs[i:i + 5], None) for i in range(0, len(xs), 5)]
    calibrate_adc_fs(nt, ld, torch.device("cpu"))
    fs2 = [f.clone() for f in ls[1].adc_fs]
    ls[1].begin_adc_fs_calibration(); nt(xs); ls[1].end_adc_fs_calibration()
    l2_ok = all(torch.allclose(a, b, rtol=1e-12) for a, b in zip(fs2, ls[1].adc_fs))
    print(f"    batch 1 vs 5 vs 24: worst relative fs difference {worst:.1e}; "
          f"layer 1 = its all-image peak: {l1_ok}; layer 2 fitted on frozen "
          f"layer 1 inputs: {l2_ok}")
    ok &= worst < 1e-9 and l1_ok and l2_ok

    print("\n[11] Wire resistance (single readout, full mesh per tile)")
    try:
        torch.manual_seed(7)
        conv = nn.Conv2d(16, 20, 3, padding=1, bias=False).double()
        x = torch.rand(2, 16, 5, 5, dtype=torch.float64)
        kw = dict(block=64, tile_k=8, r_sense=835.0, vread=0.1,
                  scale_mode="e8m0", device=torch.device("cpu"),
                  dtype=torch.float64)
        configure(100.0, 0.0, "single")
        y_lump = AnalogConv2d(conv, mode="analog", **kw)(x)
        y_ideal = AnalogConv2d(conv, mode="ideal", **kw)(x)
        y_lc = AnalogConv2d(conv, mode="corrected", **kw)(x)
        configure(100.0, 0.0, "single", r_wl=1e-9, r_drv=1e-9, r_bl=1e-9)
        y_mesh0 = AnalogConv2d(conv, mode="analog", **kw)(x)
        e0 = float((y_mesh0 - y_lump).abs().max() / y_lump.abs().max())
        configure(100.0, 0.0, "single", r_wl=0.5, r_drv=50.0, r_bl=0.5)
        y_w = AnalogConv2d(conv, mode="corrected", **kw)(x)
        configure(100.0, 0.0, "single", r_wl=0.5, r_drv=50.0, r_bl=0.5,
                  wire_correction="mesh")
        y_wm = AnalogConv2d(conv, mode="corrected", **kw)(x)
        rel = lambda y: float((y - y_ideal).abs().mean() / y_ideal.abs().mean())
        print(f"    near-zero wires == lumped model: {e0:.1e}; corrected error: "
              f"ideal wires {rel(y_lc):.1e}, wires + loading gain {rel(y_w):.2%}, "
              f"wires + mesh gain {rel(y_wm):.2%}")
        ok &= e0 < 1e-4 and rel(y_lc) < 1e-9 and 0 < rel(y_wm) <= rel(y_w)
        try:
            configure(1.0, 0.0, "split", r_wl=0.5)
            split_refused = False
        except NotImplementedError:
            split_refused = True
        print(f"    split readout with wires refused: {split_refused}")
        ok &= split_refused
    finally:
        configure()

    print("\n[12] Activation DAC and stored-alpha bits")
    try:
        torch.manual_seed(11)
        c1 = nn.Conv2d(3, 8, 3, padding=1, bias=False).double()
        c2 = nn.Conv2d(8, 8, 3, padding=1, bias=False).double()
        xs = torch.rand(20, 3, 6, 6, dtype=torch.float64)
        kw = dict(block=16, tile_k=4, r_sense=835.0, vread=0.1,
                  scale_mode="e8m0", device=torch.device("cpu"),
                  dtype=torch.float64)
        def net(mode):
            return nn.Sequential(AnalogConv2d(c1, mode=mode, adc_bits=6, **kw),
                                 nn.ReLU(),
                                 AnalogConv2d(c2, mode=mode, adc_bits=6, **kw)).eval()
        res = {}
        for clip in ("max", "99.9"):
            configure(100.0, 0.0, "single", act_bits=4, act_clip=clip)
            fits = []
            for bs in (1, 4, 20):
                nt = net("corrected")
                calibrate_layers(nt, [(xs[i:i + bs], None) for i in range(0, 20, bs)],
                                 torch.device("cpu"))
                fits.append([m.act_clip for m in act_layers(nt)])
            res[clip] = max(abs(a - b) / b for f in fits[1:] for a, b in zip(fits[0], f))
        # Levels: at most 2^4 distinct values on the second layer's input.
        configure(100.0, 0.0, "single", act_bits=4, act_clip="max")
        nt = net("ideal")
        calibrate_layers(nt, [(xs, None)], torch.device("cpu"))
        l2 = act_layers(nt)[1]
        seen = {}
        h = l2.register_forward_pre_hook(lambda m, i: seen.setdefault("x", i[0]))
        nt(xs); h.remove()
        cols = F.unfold(seen["x"], 3, padding=1)
        nlev = int(torch.unique(l2.quantize_act(cols)).numel())
        try:
            net("ideal")(xs); unfitted_refused = False
        except RuntimeError:
            unfitted_refused = True
        # Stored alpha: 8 bits stays within 0.5% of float, <= 2^b values.
        configure(100.0, 0.0, "single")
        a_f = AnalogConv2d(c2, mode="corrected", **kw).corr_s
        configure(100.0, 0.0, "single", alpha_bits=4)
        a_4 = AnalogConv2d(c2, mode="corrected", **kw).corr_s
        configure(100.0, 0.0, "single", alpha_bits=8)
        a_8 = AnalogConv2d(c2, mode="corrected", **kw).corr_s
        e8 = float(((a_8 - a_f).abs() / a_f).max())
        n4 = int(torch.unique(a_4).numel())
        print(f"    clip batch-size spread: max {res['max']:.1e}, p99.9 {res['99.9']:.1e}; "
              f"levels on a 4-bit input: {nlev} (<= 16); unfitted clip refused: "
              f"{unfitted_refused}; alpha 8-bit max error {e8:.2%}, 4-bit distinct {n4} (<= 16)")
        ok &= (res["max"] < 1e-12 and res["99.9"] < 1e-12 and nlev <= 16
               and unfitted_refused and e8 < 5e-3 and n4 <= 16)
    finally:
        configure()

    print("\n[13] Time-law alpha(t) under drift (no read-back)")
    try:
        configure(100.0, 0.0, "single")
        torch.manual_seed(13)
        c2 = nn.Conv2d(8, 8, 3, padding=1, bias=False).double()
        xs = torch.rand(6, 8, 6, 6, dtype=torch.float64)
        kw = dict(block=16, tile_k=4, r_sense=835.0, vread=0.1,
                  scale_mode="e8m0", device=torch.device("cpu"),
                  dtype=torch.float64)
        y0 = AnalogConv2d(c2, mode="corrected", **kw)(xs)
        t = 3.15e7
        # (a) uniform nu, no spread: exact in the lumped model.
        dk = dict(drift_t=t, nu_lrs=0.03, nu_hrs=0.03, nu_sigma=0.0,
                  gen=torch.Generator().manual_seed(1))
        l_tl = AnalogConv2d(c2, mode="corrected", timelaw=True, **dk, **kw)
        e_tl = float(((l_tl(xs) - y0).abs().max() / y0.abs().max()))
        e_st = float(((AnalogConv2d(c2, mode="corrected", **dk, **kw)(xs) - y0)
                      .abs().max() / y0.abs().max()))
        # closed form: alpha(t) = (t/t0)^nu + R_s G_col,0
        a0 = l_tl.corr_s
        a_t = a0 + l_tl.alpha_shift
        cf = float(((a_t - (t ** 0.03 + (a0 - 1.0))).abs()).max())
        # (b) state-dependent nu with spread: better than stale, not exact.
        def err(**x):
            g = torch.Generator().manual_seed(2)
            y = AnalogConv2d(c2, mode="corrected", drift_t=t, nu_lrs=0.01,
                             nu_hrs=0.05, nu_sigma=0.004, gen=g, **x, **kw)(xs)
            return float(((y - y0).abs().max() / y0.abs().max()))
        e2_st, e2_tl, e2_rc = err(), err(timelaw=True), err(recalibrate=True)
        print(f"    uniform nu: time-law err {e_tl:.1e}, stale err {e_st:.1e}, "
              f"closed-form mismatch {cf:.1e}; per-state nu + spread: "
              f"stale {e2_st:.2e}, time-law {e2_tl:.2e}, read-back {e2_rc:.2e}")
        # (c) read-back gain is unbiased on average under scatter + spread
        cbx = nn.Conv2d(32, 32, 3, padding=1, bias=False).double()
        xb = torch.rand(4, 32, 8, 8, dtype=torch.float64)
        kb = dict(kw, block=128, tile_k=32)
        yb0 = AnalogConv2d(cbx, mode="ideal", **kb)(xb)
        gs = []
        for sd in range(3):
            yb = AnalogConv2d(cbx, mode="corrected", sigma=0.1, drift_t=t,
                              nu_sigma=0.008, recalibrate=True,
                              gen=torch.Generator().manual_seed(50 + sd), **kb)(xb)
            gs.append(float(((yb * yb0).sum((0, 2, 3)) /
                             (yb0 * yb0).sum((0, 2, 3))).mean()))
        g_rb = sum(gs) / len(gs)
        print(f"    read-back mean channel gain at 1 y, sigma 0.1, sigma_nu 0.008: "
              f"{g_rb:.4f} (target 1; the old least-squares slope gave ~0.97)")
        ok &= (e_tl < 1e-9 and e_st > 1e-2 and cf < 1e-12 and e2_tl < e2_st
               and abs(g_rb - 1.0) < 0.015)
    finally:
        configure()

    print("\n" + "=" * 60)
    print("SELF-TEST PASSED" if ok else "SELF-TEST FAILED")
    print("=" * 60)
    return 0 if ok else 1


def configure_from_args(args):
    """configure() from the shared CLI flags, and print the device point.
    bn_baseline.py calls this too, so both scripts model the same chip."""
    configure(args.r_scale, args.r_access, args.sense, args.r_wl, args.r_drv,
              args.r_bl, args.wire_workers, args.wire_cache or None,
              args.wire_correction, args.act_bits, args.act_clip,
              args.alpha_bits)
    print(f"device point: R_LRS {R_LRS:.0f}, R_MID {R_MID:.0f}, R_HRS {R_HRS:.0f} "
          f"ohm, series {R_ACCESS:.0f} ohm, R_s {args.r_sense:g} ohm, "
          f"sense '{SENSE}', ADC full scale {args.adc_fs_mode}/"
          f"{args.adc_fs_granularity}")
    act_txt = ("full precision" if not ACT_BITS else
               f"{ACT_BITS}-bit DAC, clip "
               + (ACT_CLIP if ACT_CLIP == "max" else f"{ACT_CLIP:g} percentile"))
    print(f"activations: {act_txt}   correction factor: "
          f"{'float' if not ALPHA_BITS else f'{ALPHA_BITS}-bit'}")
    if WIRE is None:
        print("wires: ideal (lumped shared-sense model)")
    else:
        print(f"wires: R_WL {WIRE['r_wl']:g} ohm/cell, R_DRV {WIRE['r_drv']:g} ohm, "
              f"R_BL {WIRE['r_bl']:g} ohm/cell, full mesh per tile, "
              f"{WIRE['correction']} gain, {WIRE['workers']} workers, "
              f"cache {WIRE['cache'] or 'off'}")


def add_device_args(ap):
    """Device, readout and wire flags shared with bn_baseline.py."""
    ap.add_argument("--act-bits", type=int, default=0,
                    help="Activation DAC bits (0 = full precision). Unsigned "
                         "levels on [0, clip]; applied in every mode, "
                         "including the digital ceiling.")
    ap.add_argument("--act-clip", default="max",
                    help="Activation clip per layer, fitted on the calibration "
                         "images: 'max' or a percentile such as 99.99.")
    ap.add_argument("--alpha-bits", type=int, default=0,
                    help="Bits of the stored correction factor (0 = float); "
                         "affine per layer.")
    ap.add_argument("--sense", default="split", choices=["split", "single"],
                    help="'split' (default): one ADC per bitline, two per "
                         "column, subtracted digitally. 'single': sign-"
                         "weighted 2T2R, negative cells driven with -V, both "
                         "cells on one node, one ADC per column.")
    ap.add_argument("--r-wl", type=float, default=0.0,
                    help="Wordline wire resistance per cell pitch, ohm. Any of "
                         "--r-wl/--r-drv/--r-bl > 0 switches on the full mesh "
                         "solve (wire_mesh.py). --sense single only.")
    ap.add_argument("--r-drv", type=float, default=0.0,
                    help="Wordline driver resistance, ohm.")
    ap.add_argument("--r-bl", type=float, default=0.0,
                    help="Bitline wire resistance per cell, ohm.")
    ap.add_argument("--wire-correction", default="loading",
                    choices=["loading", "mesh"],
                    help="Gain per column with wires. loading (default): the "
                         "paper's 1 + Rs*sum(G), which ignores the wires. "
                         "mesh: least-squares fit to the compile-time mesh "
                         "coefficients (needs the wire values, no data).")
    ap.add_argument("--wire-workers", type=int,
                    default=max(1, min(8, (os.cpu_count() or 2) - 1)),
                    help="Processes for the mesh solves (default: CPUs - 1, "
                         "at most 8; each worker imports torch, ~0.3 GB RAM).")
    ap.add_argument("--wire-cache", default=os.path.expanduser("~/.cache/fp2_wire"),
                    help="Directory for cached mesh coefficients ('' = off).")
    ap.add_argument("--r-scale", type=float, default=1.0,
                    help="Multiply R_LRS, R_MID and R_HRS (contrast fixed). "
                         "100 gives R_LRS = 54.3 kohm.")
    ap.add_argument("--r-access", type=float, default=0.0,
                    help="Series resistance per cell, ohm (access transistor, "
                         "linear stand-in).")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--block-size", type=int, default=32)
    ap.add_argument("--sweep", default=None,
                    help="Comma-separated block sizes; expects qat_b<B>.pth from "
                         "codesign_sweep.py")
    ap.add_argument("--ckpt-pattern", default="qat_b{B}.pth")
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--dataset", default="cifar10", choices=sorted(DATASETS),
                    help="Must match what the checkpoint was trained on: the "
                         "normalisation constants differ, and a mismatch quietly "
                         "costs a few accuracy points.")
    ap.add_argument("--num-classes", type=int, default=0,
                    help="0 = infer from --dataset (10 for cifar10, 100 for "
                         "cifar100). Override only for a wider head.")
    ap.add_argument("--max-images", type=int, default=2000,
                    help="0 = all 10000. The analog path is ~100x slower than a "
                         "normal forward pass, so start small and scale up once "
                         "the wall time is known up front.")
    ap.add_argument("--batch-size", type=int, default=128,
                    help="Larger batches keep the GPU fed: each tile is one "
                         "matmul of [M,K]x[M, N*L], so N multiplies the useful "
                         "work per kernel launch.")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"],
                    help="float64 is ~64x slower on consumer NVIDIA parts (the "
                         "RTX 4070 has 1/64 FP64 throughput) and buys nothing "
                         "here: --self-test measures float32 against float64 and "
                         "the difference is ~1e-7 relative, six orders of "
                         "magnitude below the quantization effects being studied.")
    ap.add_argument("--tile-k", type=int, default=16)
    ap.add_argument("--r-sense", type=float, default=20.0)
    ap.add_argument("--vread", type=float, default=0.1)
    ap.add_argument("--scale-mode", default="e8m0", choices=["e8m0", "fp8", "none"])
    ap.add_argument("--no-skip-first-last", action="store_true",
                    help="Also put conv1 on the crossbar (the deployed model does not)")
    ap.add_argument("--no-gain-correct", action="store_true",
                    help="Skip the per-column loading-gain calibration run. The "
                         "calibrated number is the one worth reporting: the raw "
                         "readout is penalised for a deterministic scale factor "
                         "that a per-column constant removes exactly.")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out-csv", default=None)
    ap.add_argument("--variability", default=None, metavar="S1,S2,...",
                    help="Run the device-variability sweep instead of the mode "
                         "comparison. Comma-separated log-normal sigmas, e.g. "
                         "0,0.05,0.1,0.2. ReRAM programming spread is typically "
                         "5-20%%.")
    ap.add_argument("--adc-bits", type=int, default=0,
                    help="Quantize each bitline voltage to N bits before the "
                         "gain correction and the differential subtraction. "
                         "0 (default) = exact readout, which is optimistic.")
    ap.add_argument("--adc-fs-mode", default="calibrated",
                    choices=["calibrated", "oracle"],
                    help="How the ADC full scale is set. 'calibrated' (default): "
                         "fitted on --adc-fs-calib-images TRAINING images, then "
                         "frozen; test inputs above it clip. 'oracle': the peak "
                         "of the current test batch, as in runs before "
                         "2026-11-17 -- optimistic and batch-size dependent.")
    ap.add_argument("--adc-fs-calib-images", type=int, default=512,
                    help="Training images used to fit the ADC full scale.")
    ap.add_argument("--adc-fs-headroom", type=float, default=1.0,
                    help="Multiply the calibrated full scale by this. >1 trades "
                         "LSB size for less clipping.")
    ap.add_argument("--adc-fs-granularity", default="tile",
                    choices=["tile", "layer", "bitline"],
                    help="One full-scale reference per tile, or one per layer.")
    add_device_args(ap)
    ap.add_argument("--adc-sweep", default=None, metavar="N1,N2,...",
                    help="Sweep ADC resolution at each block size, e.g. 4,5,6,8,10. "
                         "Answers whether tall tiles demand more ADC bits and so "
                         "hand back the energy they saved.")
    ap.add_argument("--drift", default=None, metavar="T1,T2,...",
                    help="Retention times in SECONDS, e.g. "
                         "1,3600,86400,2592000,31536000 for 1s/1h/1d/1mo/1y. "
                         "Runs the conductance-drift sweep.")
    ap.add_argument("--drift-seeds", type=int, default=3)
    ap.add_argument("--drift-modes", default="raw,stale,recalib,timelaw",
                    help="Drift policies to run (comma-separated): raw, stale, "
                         "recalib (read-back refresh), timelaw (predictive "
                         "alpha(t) from elapsed time, no read-back).")
    ap.add_argument("--drift-sigma", type=float, default=0.1,
                    help="Programming scatter present alongside drift. Drift "
                         "acts on an array that was already imperfectly "
                         "written, so testing drift at sigma=0 would flatter it.")
    ap.add_argument("--nu-lrs", type=float, default=0.01,
                    help="Drift exponent for programmed-ON cells. LRS holds a "
                         "stable filament and relaxes slowly.")
    ap.add_argument("--nu-hrs", type=float, default=0.05,
                    help="Drift exponent for OFF cells. HRS has no stable "
                         "filament and relaxes faster.")
    ap.add_argument("--nu-sigma", type=float, default=0.004,
                    help="Cell-to-cell spread of the drift exponent. THIS is "
                         "the term calibration cannot remove: a uniform drift "
                         "is a known scale factor, a dispersed one is not.")
    ap.add_argument("--variability-modes", default="raw,blind,measured",
                    help="Which of raw, blind, measured to run in the "
                         "variability sweep (comma-separated; 'wverify' is an "
                         "old alias of 'measured'). measured = per-chip alpha "
                         "from read-back conductances. Each seed uses the same "
                         "chip for every mode.")
    ap.add_argument("--variability-seeds", type=int, default=3,
                    help="Independent device instances per sigma. Variability is "
                         "frozen per instance, so one seed is one chip.")
    args = ap.parse_args()

    if args.self_test:
        raise SystemExit(self_test())
    if not TORCH_OK:
        raise SystemExit("torch/torchvision required")
    if not args.num_classes:
        args.num_classes = DATASETS[args.dataset][3]
        print(f"dataset: {args.dataset} ({args.num_classes} classes)")

    configure_from_args(args)

    device = torch.device("cuda" if (args.device in ("auto", "cuda")
                                     and torch.cuda.is_available()) else "cpu")
    print(f"device: {device}")
    if device.type == "cuda":
        print(f"  {torch.cuda.get_device_name(0)}")

    rows = []
    if args.drift:
        blocks = ([int(b) for b in args.sweep.split(",")] if args.sweep
                  else [args.block_size])
        for B in blocks:
            ck = args.ckpt_pattern.format(B=B) if args.sweep else args.checkpoint
            if not ck or not os.path.exists(ck):
                print(f"  skipping B={B}: {ck} not found", file=sys.stderr)
                continue
            rows.extend(drift_sweep(ck, B, args, device))
        if rows:
            print("\n" + "=" * 84)
            print("DOES A COMPILE-TIME CALIBRATION GO STALE AS THE DEVICE DRIFTS?")
            print("=" * 84)
            dm = [k for k in ("raw", "stale", "recalib", "timelaw")
                  if k in args.drift_modes.split(",")]
            print(f"{'B':>5}{'t':>8}" + "".join(f"{k + ' %':>11}" for k in dm)
                  + f"{'ceiling %':>11}")
            print("-" * 84)
            for r in rows:
                print(f"{r['block_size']:>5}{r['t_label']:>8}"
                      + "".join(f"{r[k]:>11.2f}" for k in dm)
                      + f"{r['acc_ideal']:>11.2f}")
            print("-" * 84)
            if "stale" in dm:
                worst = min(rows, key=lambda r: r["stale"])
                print(f"Worst stale point: B={worst['block_size']}, t={worst['t_label']}, "
                      f"{worst['stale']:.2f}% vs {worst['acc_ideal']:.2f}% ceiling.")
                for k in ("recalib", "timelaw"):
                    if k in dm:
                        print(f"  {k} at that point: {worst[k]-worst['stale']:+.2f} pts.")
            print("\n`stale` holding   -> calibration is compile-time.")
            print("only `recalib`    -> periodic read-back and refresh needed.")
            print("neither holding   -> drift, not the divider, limits tile height.")
    elif args.adc_sweep:
        blocks = ([int(b) for b in args.sweep.split(",")] if args.sweep
                  else [args.block_size])
        for B in blocks:
            ck = args.ckpt_pattern.format(B=B) if args.sweep else args.checkpoint
            if not ck or not os.path.exists(ck):
                print(f"  skipping B={B}: {ck} not found", file=sys.stderr)
                continue
            rows.extend(adc_sweep(ck, B, args, device))
        if rows:
            bits = sorted({r["adc_bits"] for r in rows if r["adc_bits"]})
            blks = sorted({r["block_size"] for r in rows})
            lut = {(r["block_size"], r["adc_bits"]): r["acc_corrected"] for r in rows}
            print("\n" + "=" * 78)
            print("DOES A TALLER TILE DEMAND A WIDER ADC?")
            print("=" * 78)
            print("Top-1 (%) after gain calibration")
            # Header assembled outside the f-string: a backslash inside an
            # f-string expression is only legal from Python 3.12 (PEP 701),
            # and this repo should run on 3.10/3.11 too.
            corner = "B" + chr(92) + "bits"
            print(f"{corner:>8}" + "".join(f"{b:>9}" for b in bits) + f"{'exact':>9}")
            print("-" * 78)
            for b in blks:
                line = f"{b:>8}" + "".join(
                    f"{lut.get((b, nb), float('nan')):>9.2f}" for nb in bits)
                line += f"{lut.get((b, 0), float('nan')):>9.2f}"
                print(line)
            print("-" * 78)
            print("Read down a column: if the bits needed to stay within ~1 pt of "
                  "exact grow with B,\nthe ADC energy saved by amortising over more "
                  "rows is partly handed back, because\nSAR energy scales as 2^N. "
                  "The net efficiency curve in hw_model assumed a FIXED\n8-bit "
                  "converter at every B -- if this table says otherwise, that curve "
                  "needs redoing\nwith per-B ADC resolution, and the 2.8x figure "
                  "will shrink.")
    elif args.variability:
        blocks = ([int(b) for b in args.sweep.split(",")] if args.sweep
                  else [args.block_size])
        for B in blocks:
            ck = args.ckpt_pattern.format(B=B) if args.sweep else args.checkpoint
            if not ck or not os.path.exists(ck):
                print(f"  skipping B={B}: {ck} not found", file=sys.stderr)
                continue
            rows.extend(variability_sweep(ck, B, args, device))
        if rows:
            print("\n" + "=" * 78)
            print("DOES THE GAIN CALIBRATION SURVIVE DEVICE VARIABILITY?")
            print("=" * 78)
            print(f"{'B':>5}{'sigma':>8}{'raw %':>9}{'blind %':>10}{'meas-a %':>12}")
            print("-" * 78)
            for r in rows:
                print(f"{r['block_size']:>5}{r['sigma']:>8.1%}"
                      f"{r.get('raw', float('nan')):>9.2f}"
                      f"{r.get('blind', float('nan')):>10.2f}"
                      f"{r.get('measured', float('nan')):>12.2f}")
            print("-" * 78)
            base = [r for r in rows if r["sigma"] == 0]
            worst = [r for r in rows if r["sigma"] == max(x["sigma"] for x in rows)]
            if base and worst and "blind" in base[0] and "blind" in worst[0]:
                d = worst[0]["blind"] - base[0]["blind"]
                print(f"Blind calibration loses {abs(d):.2f} pts going from "
                      f"sigma=0 to sigma={worst[0]['sigma']:.0%}.")
                print("Under a few points: the contribution stands as written -- the "
                      "correction is\ncomputable at compile time from the programmed "
                      "targets alone.\nLarger, but measured-alpha holds: the contribution "
                      "becomes 'calibrate from measured\nconductances', which costs a "
                      "read-back per cell.\nNeither holds: tile height is limited by "
                      "device variability, not by the divider,\nand that is the paper "
                      "instead.")
    elif args.sweep:
        for B in [int(b) for b in args.sweep.split(",")]:
            ck = args.ckpt_pattern.format(B=B)
            if not os.path.exists(ck):
                print(f"  skipping B={B}: {ck} not found", file=sys.stderr)
                continue
            rows.append(eval_one(ck, B, args, device))
    else:
        if not args.checkpoint:
            raise SystemExit("need --checkpoint or --sweep")
        rows.append(eval_one(args.checkpoint, args.block_size, args, device))

    # Guard on acc_analog, not acc_ideal: the drift sweep also emits
    # acc_ideal (its ceiling), so the old guard let drift rows fall into
    # the accuracy printer and KeyError on acc_analog -- after a 2h run,
    # and before the CSV was written.
    if len(rows) > 1 and "acc_analog" in rows[0]:
        has_corr = "acc_corrected" in rows[0]
        print("\n" + "=" * 84)
        print("DOES THE ANALOG READOUT COST ACCURACY, AND IS THE COST REAL OR CALIBRATABLE?")
        print("=" * 84)
        hdr = f"{'B=M':>5}{'FP2 digital':>13}{'raw analog':>12}{'cost':>8}"
        if has_corr:
            hdr += f"{'calibrated':>12}{'cost':>8}{'recovered':>11}"
        print(hdr)
        print("-" * 84)
        for r in rows:
            line = (f"{r['block_size']:>5}{r['acc_ideal']:>13.2f}"
                    f"{r['acc_analog']:>12.2f}{r['analog_cost_pts']:>+8.2f}")
            if has_corr:
                line += (f"{r['acc_corrected']:>12.2f}"
                         f"{r['corrected_cost_pts']:>+8.2f}"
                         f"{r['recovered_pts']:>+11.2f}")
            print(line)
        print("-" * 84)
        raw_best = max(rows, key=lambda r: r["acc_analog"])
        print(f"Raw readout is best at B={raw_best['block_size']} "
              f"({raw_best['acc_analog']:.2f}%): the shared-Rsense loading gain "
              f"grows with column\nheight, so the larger blocks that win on energy "
              f"lose catastrophically on accuracy.")
        if has_corr:
            corr_best = max(rows, key=lambda r: r["acc_corrected"])
            spread = max(r["corrected_cost_pts"] for r in rows) - \
                     min(r["corrected_cost_pts"] for r in rows)
            print(f"After per-column gain calibration the best is B="
                  f"{corr_best['block_size']} ({corr_best['acc_corrected']:.2f}%), "
                  f"and the cost varies\nby {spread:.2f} pts across B.")
            print("\nIf the calibrated cost is ~0 at every B, then this model's entire "
                  "'analog error'\nwas a deterministic scale factor and the SNR_analog "
                  "column in every earlier CSV\noverstates the penalty. That is the "
                  "expected outcome -- the model is noiseless, so\nevery error in it is "
                  "systematic. It does NOT mean a real crossbar is free: device\n"
                  "variability, read noise, drift and ADC quantisation are all absent "
                  "here, and they\nare what actually sets the analog floor. Say so "
                  "explicitly in the paper.")

    if args.out_csv and rows:
        with open(args.out_csv, "w", newline="") as f:
            # Union of keys across all rows, not rows[0]'s: the sigma=0 row of
            # a variability sweep skips the measured-alpha branch (it is
            # identical to blind calibration there) and so carries fewer
            # columns. restval fills the gaps rather than raising.
            cols, seen = [], set()
            for r in rows:
                for k in r:
                    if k not in seen:
                        seen.add(k); cols.append(k)
            w = csv.DictWriter(f, fieldnames=cols, restval="")
            w.writeheader(); w.writerows(rows)
        print(f"\nWrote {args.out_csv}")


if __name__ == "__main__":
    main()
