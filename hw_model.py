#!/usr/bin/env python3
"""hw_model.py
Analytical AREA / POWER / DELAY model for the FP2-E1M0 2T2R ReRAM crossbar
accelerator, with every assumption exposed as a named, overridable constant.

Outputs are labelled by provenance so the three tiers are not conflated:

  [SIM]   Measured by ngspice on the actual weight/activation data. Array
          read power and DC operating point, ingested from
          ngspice_full_sweep.py via --power-csv.

  [MODEL] Closed-form expression over the assumption constants below.
          Bitline settling delay, energy/MAC, throughput. The algebra is
          exact; the inputs are assumptions.

  [ASSUM] Literature-typical value for a technology this script has no PDK
          for: cell area in F^2, ADC area and figure of merit, wire
          capacitance. Right order of magnitude, not measurements. Each is a
          module-level constant, overridable via --set NAME=VALUE.

Usage:
    python3 hw_model.py --self-test

    # Model the deployed CIFAR ResNet-18 mapping, array power from real ngspice
    python3 hw_model.py --layers-csv results_cifar_qat_deployed.csv         --power-csv ngspice_full_summary.csv --adc-bits 8 --report hw_report.json

    # Where does the tile-size optimum sit?
    python3 hw_model.py --layers-csv results_cifar_qat_deployed.csv --sweep-m

    # Override any assumption
    python3 hw_model.py --layers-csv results_cifar_qat_deployed.csv         --set TECH_F_NM=28 --set CELL_AREA_F2=25 --set ADC_FOM_FJ_PER_CONV_STEP=10"""
import argparse
import json
import math
import os
import sys

import numpy as np

try:
    import column_mac_test as col
    R_LRS = col.R_FOR_MAGNITUDE[1.0]
    R_MID = col.R_FOR_MAGNITUDE[0.5]
    R_HRS = col.R_FOR_MAGNITUDE[0.0]
except Exception:  # allow standalone use
    R_LRS, R_MID, R_HRS = 542.8, 1099.8, 218587.2


# =============================================================================
# ASSUMPTIONS -- every one of these is a placeholder, to be replaced with
# PDK data before publishing. Units are in the name.
# =============================================================================
ASSUMPTIONS = {
    # ---- technology -------------------------------------------------------
    "TECH_F_NM": 65.0,
    # 1T1R footprint in F^2. The select transistor must pass the SET/RESET
    # current, so the cell is far above the 6F^2 crosspoint ideal. Published
    # 1T1R macros span 20-60 F^2; 40 is mid-range.
    "CELL_AREA_F2": 40.0,
    # Row decoders, write drivers, precharge and array routing, as a
    # multiplier on raw cell area. Typical range 1.3-1.6.
    "ARRAY_PERIPHERY_OVERHEAD": 1.4,

    # ---- ADC (per column, time-multiplexed across COLS_PER_ADC columns) ----
    # Measured requirement on the full test set, flat in B.
    "ADC_BITS": 6.0,
    # Walden figure of merit: energy per conversion = FOM * 2^bits. Bracketed
    # by two cited parts rather than asserted:
    #   Tai et al., ISSCC 2014 11.2, 10b 200kS/s SAR, 40nm: 0.85 fJ/conv-step.
    #   65nm 12b 30MS/s ADC w/ capacitive reference scaling: 410 fJ/conv-step.
    # This design needs ~83 MS/s at 6 bits; FOM degrades with both speed and
    # resolution, so 20 fJ sits inside that bracket.
    "ADC_FOM_FJ_PER_CONV_STEP": 20.0,

    # Area is the weaker of the two assumptions and errs optimistic. Tai's
    # 10-bit core is 0.0065 mm2 at 40nm = 0.0172 mm2 at 65nm by (65/40)^2.
    # A 6-bit converter needs ~1/16 the capacitor array -> 0.0011 mm2. The
    # value depends on how 10b area scales to 6b, so both bounds are kept
    # and should be reported alongside the nominal.
    "ADC_AREA_MM2": 0.005,
    "ADC_AREA_MM2_PESSIMISTIC": 0.0172,
    "ADC_AREA_MM2_OPTIMISTIC": 0.0011,
    "ADC_CLK_MHZ": 500.0,         # SAR internal clock; conversion takes ADC_BITS cycles
    "COLS_PER_ADC": 8.0,          # column mux ratio -> ADC area amortization

    # ---- readout scheme ------------------------------------------------------
    # Set by --sense. Do not edit these two by hand.
    #   split  (SENSE_SINGLE=0): G+ and G- on separate bitlines, one ADC each.
    #          Each branch is rescaled by its own (1 + Rs*G_branch) before the
    #          digital subtraction. Unipolar wordline drive.
    #   single (SENSE_SINGLE=1): G+ and G- on ONE bitline, driven +V and -V
    #          (bipolar drive). The bitline carries the signed sum, one ADC
    #          converts it, and one gain 1 + Rs*(G+_col + G-_col) corrects it
    #          exactly, because both branches see the same node.
    #          Costs: 2 drivers per logical row (+V and -V); half the ADCs.
    # A conventional differential sense amp (two bitlines subtracted in
    # analog) is NOT modelled: alpha_p != alpha_n makes the correction
    # impossible there.
    "ADCS_PER_COLUMN": 2.0,
    "SENSE_SINGLE": 0.0,
    # Drivers per logical row: 1 for unipolar drive, 2 for bipolar.
    "DRIVE_POLARITIES": 1.0,

    # ---- ADC reference ------------------------------------------------------
    # Set by --adc-ref. 'shared': one full-scale reference per tile.
    # 'bitline': each column has its own full scale, held as a REF_TRIM_BITS
    # code and applied by a small reference DAC in each ADC as the mux steps.
    # [ASSUM] area of that reference DAC (binary cap array, 4 bits) and one
    # register bit per code bit per converted column. Switching energy of the
    # reference is treated as negligible next to the conversion.
    "ADC_REF_PER_BITLINE": 0.0,
    "REF_TRIM_BITS": 4.0,
    "REF_DAC_AREA_UM2_PER_ADC": 50.0,
    "REG_BIT_AREA_UM2": 1.0,

    # ---- input drive (per row) --------------------------------------------
    # Two schemes for getting a multi-bit activation onto the wordline:
    #   parallel DAC  one multi-level DAC per row, all bits in a single read.
    #                 Area set by the 2^bits unit elements.
    #   bit-serial    one 1-bit driver per row over DAC_BITS cycles with
    #                 digital shift-add. NeuroSim's default. Costs DAC_BITS
    #                 times the read cycles.
    #
    # Both schemes below are built from unit-element counts instead.
    #
    # Parallel DAC is the default because analog_eval's ADC sweep applied the
    # converter to a full multi-bit read, so the measured 6-bit requirement
    # describes that scheme. Bit-serial fires the ADC per activation bit and
    # needs its own sweep before its energy model can be used; the 4x is an
    # upper bound, not a measured cost.
    "INPUT_SCHEME_BITSERIAL": 0.0,     # 1 = bit-serial, 0 = parallel DAC
    "DAC_BITS": 4.0,
    # Unit element of a capacitive/binary-weighted DAC at 65nm: one unit cap
    # plus its switch. A 4-bit converter needs 2^4 of them.
    "DAC_UNIT_AREA_UM2": 3.0,
    # A 1-bit wordline driver is a level shifter plus an inverter chain,
    # order 20 transistors, which at 65nm with routing is a few um^2.
    "WL_DRIVER_AREA_UM2": 8.0,
    "DAC_ENERGY_PJ_PER_ACTIVATION": 0.05,
    # Shift-add accumulation of the bit-serial partial products, per column
    # per activation bit.
    "SHIFTADD_ENERGY_PJ": 0.02,
    "SHIFTADD_AREA_UM2": 120.0,

    # ---- interconnect ----------------------------------------------------
    # Bitline capacitance contributed per cell (junction + wire over one cell
    # pitch). 0.2 fF/cell is a common order of magnitude at 65nm.
    "BITLINE_CAP_FF_PER_CELL": 0.2,
    "BITLINE_RES_OHM_PER_CELL": 0.5,   # metal resistance over one cell pitch

    # ---- operating point (must match the simulated configuration) ----------
    "R_SENSE_OHM": 20.0,
    # Multiplies R_LRS, R_MID, R_HRS (contrast fixed), as analog_eval.py
    # --r-scale. Used by the settling model and by the fallback array power
    # when no --power-csv is given. Set by --r-scale.
    "R_SCALE": 1.0,

    # ---- digital correction multiply (W10) --------------------------------
    # Each conversion is multiplied by its stored factor s*alpha before the
    # partial sums are added: one ADC_BITS x ALPHA_BITS fixed-point multiply
    # per conversion. Set by --alpha-bits. [ASSUM] array multiplier energy ~
    # bits_a * bits_b. Anchor: 8x8-bit integer multiply 0.2 pJ at 45 nm
    # (Horowitz, ISSCC 2014), x2 for 65 nm (capacitance ~ node, slightly higher
    # supply) -> 0.2/64*2 pJ per bit^2.
    "ALPHA_BITS": 0.0,
    "MULT_PJ_PER_BIT2": 0.2 / 64 * 2.0,

    # ---- transimpedance alternative (W13), reported, not costed -----------
    # [ASSUM] per-TIA power and area. WAKE is the extra on-time a duty-cycled
    # TIA needs before its tile can be read.
    "TIA_POWER_UW": 12.0,
    "TIA_AREA_UM2": 1000.0,
    "TIA_WAKE_NS": 5.0,
    "V_READ_V": 0.1,

    # ---- ReRAM write cost --------------------------------------------------
    # SET/RESET draws orders of magnitude more current than a read and real
    # macros loop on write-verify, so 100 pJ / 100 ns per cell is the
    # optimistic end of published 1T1R figures. Mirrors codesign_sweep.BASE.
    "RERAM_WRITE_PJ_PER_CELL": 100.0,
    "RERAM_WRITE_NS_PER_CELL": 100.0,

    # ---- array read power fallback ---------------------------------------
    # From ngspice_full_summary.csv: mean 85.8 uW for a 32x16 tile (512 weight
    # pairs) at 41% utilisation over a 16 ns read. Used only when --power-csv
    # is absent. Re-anchor if the operating point changes.
    "ARRAY_REF_UW_PER_TILE": 85.8,
    "ARRAY_REF_CELLS": 512.0,
    "ARRAY_REF_UTIL": 0.41,

    # ---- digital accumulation --------------------------------------------
    # Energy to add one partial sum into the accumulator, per column, per
    # M-tile beyond the first. Order of a 16-bit add at 65nm.
    "PSUM_ADD_ENERGY_PJ": 0.05,
    "PSUM_ADDER_AREA_MM2": 0.0002,
}


def F_um():
    return ASSUMPTIONS["TECH_F_NM"] / 1000.0


# =============================================================================
# Area
# =============================================================================
def area_model(tile_m, tile_k, n_tiles_physical):
    """Area of ONE physical tile plus its periphery, and the total for
    n_tiles_physical instantiated tiles. 2T2R => 2 cells per synapse."""
    f = F_um()
    cell_um2 = ASSUMPTIONS["CELL_AREA_F2"] * f * f
    cells_per_tile = 2 * tile_m * tile_k
    array_um2 = cells_per_tile * cell_um2 * ASSUMPTIONS["ARRAY_PERIPHERY_OVERHEAD"]

    n_adc = ASSUMPTIONS["ADCS_PER_COLUMN"] * tile_k / ASSUMPTIONS["COLS_PER_ADC"]
    adc_um2 = n_adc * ASSUMPTIONS["ADC_AREA_MM2"] * 1e6
    if ASSUMPTIONS["ADC_REF_PER_BITLINE"] >= 0.5:
        n_codes = ASSUMPTIONS["ADCS_PER_COLUMN"] * tile_k
        adc_um2 += (n_adc * ASSUMPTIONS["REF_DAC_AREA_UM2_PER_ADC"]
                    + n_codes * ASSUMPTIONS["REF_TRIM_BITS"]
                    * ASSUMPTIONS["REG_BIT_AREA_UM2"])
    n_drv = tile_m * ASSUMPTIONS["DRIVE_POLARITIES"]

    bitserial = ASSUMPTIONS["INPUT_SCHEME_BITSERIAL"] >= 0.5
    if bitserial:
        dac_um2 = n_drv * ASSUMPTIONS["WL_DRIVER_AREA_UM2"]
        shiftadd_um2 = tile_k * ASSUMPTIONS["SHIFTADD_AREA_UM2"]
    else:
        dac_um2 = (n_drv * ASSUMPTIONS["DAC_UNIT_AREA_UM2"]
                   * (2 ** ASSUMPTIONS["DAC_BITS"]))
        shiftadd_um2 = 0.0
    psum_um2 = tile_k * ASSUMPTIONS["PSUM_ADDER_AREA_MM2"] * 1e6

    tile_um2 = array_um2 + adc_um2 + dac_um2 + psum_um2 + shiftadd_um2
    return dict(
        cells_per_tile=cells_per_tile,
        array_um2=array_um2, adc_um2=adc_um2, dac_um2=dac_um2,
        psum_um2=psum_um2, shiftadd_um2=shiftadd_um2,
        tile_um2=tile_um2,
        array_frac=array_um2 / tile_um2, adc_frac=adc_um2 / tile_um2,
        dac_frac=dac_um2 / tile_um2,
        n_tiles=n_tiles_physical,
        total_mm2=tile_um2 * n_tiles_physical / 1e6,
        adc_count_per_tile=n_adc,
        input_scheme="bit-serial" if bitserial else f"{ASSUMPTIONS['DAC_BITS']:.0f}-bit DAC",
    )


# =============================================================================
# Delay
# =============================================================================
def delay_model(tile_m, tile_k, cell_util):
    """Bitline settling + ADC conversion for one tile read.

    Settling: the bitline node sees R_eff = R_sense in parallel with the
    parallel combination of all M cell resistances on that column, and
    C_bl = M * BITLINE_CAP_FF_PER_CELL. With R_sense at 20 ohm the sense
    resistor dominates R_eff hard, which is exactly why this topology settles
    fast and also exactly why it loads the column and costs SNR -- the same
    trade-off from the other end."""
    # A utilization-weighted average cell conductance on one column
    rs = ASSUMPTIONS["R_SCALE"]
    g_avg = (cell_util * (1.0 / (R_LRS * rs)) + (1.0 - cell_util) * (1.0 / (R_HRS * rs)))
    # single readout: both cells of a weight sit on the one bitline, so it is
    # 2M cells long; the cell of the unused polarity is at HRS.
    single = ASSUMPTIONS["SENSE_SINGLE"] >= 0.5
    n_cells = 2 * tile_m if single else tile_m
    g_col = (tile_m * g_avg + (tile_m / (R_HRS * rs) if single else 0.0)
             + 1.0 / ASSUMPTIONS["R_SENSE_OHM"])
    r_eff = 1.0 / g_col
    r_wire = ASSUMPTIONS["BITLINE_RES_OHM_PER_CELL"] * n_cells
    c_bl = n_cells * ASSUMPTIONS["BITLINE_CAP_FF_PER_CELL"] * 1e-15

    # Distributed RC of the bitline itself contributes ~R*C/2 (Elmore)
    tau = (r_eff + r_wire / 2.0) * c_bl
    n_tau = ASSUMPTIONS["ADC_BITS"] * math.log(2.0)
    t_settle_s = n_tau * tau

    t_adc_s = ASSUMPTIONS["ADC_BITS"] / (ASSUMPTIONS["ADC_CLK_MHZ"] * 1e6)
    t_tile_s = t_settle_s + t_adc_s
    if ASSUMPTIONS["INPUT_SCHEME_BITSERIAL"] >= 0.5:
        t_tile_s *= ASSUMPTIONS["DAC_BITS"]
    return dict(
        r_eff_ohm=r_eff, c_bl_ff=c_bl * 1e15, tau_ps=tau * 1e12,
        t_settle_ns=t_settle_s * 1e9, t_adc_ns=t_adc_s * 1e9,
        t_tile_ns=t_tile_s * 1e9,
        settle_frac=t_settle_s / t_tile_s,
        macs_per_tile_read=tile_m * tile_k,
        tops_per_tile=2.0 * tile_m * tile_k / t_tile_s / 1e12,  # 2 ops per MAC
    )


# =============================================================================
# Power / energy
# =============================================================================
def reprogram_model(total_logical_tiles, physical_tiles, tile_m, tile_k,
                    batch_size=1):
    """Energy and time to reprogram the array between passes.

    Returns per-inference figures, already divided by batch_size."""
    if physical_tiles >= total_logical_tiles:
        return dict(reloads_per_inference=0.0, cells_written=0,
                    energy_j=0.0, time_s=0.0, resident=True,
                    breakeven_batch=float("nan"))
    cells = total_logical_tiles * 2 * tile_m * tile_k
    e = cells * ASSUMPTIONS["RERAM_WRITE_PJ_PER_CELL"] * 1e-12 / max(batch_size, 1)
    t = cells * ASSUMPTIONS["RERAM_WRITE_NS_PER_CELL"] * 1e-9 / max(batch_size, 1)
    return dict(reloads_per_inference=total_logical_tiles / physical_tiles,
                cells_written=cells, energy_j=e, time_s=t, resident=False,
                breakeven_batch=float("nan"))


def energy_model(tile_m, tile_k, t_tile_s, array_power_w):
    """Energy for one tile read, decomposed. array_power_w should come from
    ngspice ([SIM]); everything else is [MODEL] on [ASSUM] inputs."""
    e_array = array_power_w * t_tile_s
    # split: one conversion per bitline polarity; single: one per column.
    n_conv = ASSUMPTIONS["ADCS_PER_COLUMN"] * tile_k
    e_adc = n_conv * (ASSUMPTIONS["ADC_FOM_FJ_PER_CONV_STEP"] * 1e-15
                      * (2 ** ASSUMPTIONS["ADC_BITS"]))
    e_dac = (tile_m * ASSUMPTIONS["DRIVE_POLARITIES"]
             * ASSUMPTIONS["DAC_ENERGY_PJ_PER_ACTIVATION"] * 1e-12)
    e_psum = tile_k * ASSUMPTIONS["PSUM_ADD_ENERGY_PJ"] * 1e-12
    e_mult = (n_conv * ASSUMPTIONS["ADC_BITS"] * ASSUMPTIONS["ALPHA_BITS"]
              * ASSUMPTIONS["MULT_PJ_PER_BIT2"] * 1e-12)
    if ASSUMPTIONS["INPUT_SCHEME_BITSERIAL"] >= 0.5:
        # One read per activation bit: the ADC fires DAC_BITS times and each
        # partial product is shift-added.
        nb = ASSUMPTIONS["DAC_BITS"]
        e_adc *= nb
        e_mult *= nb
        e_psum += tile_k * nb * ASSUMPTIONS["SHIFTADD_ENERGY_PJ"] * 1e-12

    e_total = e_array + e_adc + e_dac + e_psum + e_mult
    macs = tile_m * tile_k
    return dict(
        e_array_pj=e_array * 1e12, e_adc_pj=e_adc * 1e12,
        e_dac_pj=e_dac * 1e12, e_psum_pj=e_psum * 1e12,
        e_mult_pj=e_mult * 1e12, e_total_pj=e_total * 1e12,
        adc_frac=e_adc / e_total, array_frac=e_array / e_total,
        mult_frac=e_mult / e_total, dac_frac=e_dac / e_total,
        fj_per_mac=e_total * 1e15 / macs,
        power_w=e_total / t_tile_s,
        tops_per_w=2.0 * macs / e_total / 1e12,
    )


# =============================================================================
# Network-level rollup
# =============================================================================
# Output positions per inference for the CIFAR ResNet-18 used here: a 3x3 stem
# at stride 1 and no max-pool, so the four stages produce 32x32, 16x16, 8x8 and
# 4x4 feature maps. A conv weight is reused at every output position, so ONE
# tile read covers only one position.
RESNET18_CIFAR_POSITIONS = {"layer1": 32 * 32, "layer2": 16 * 16,
                            "layer3": 8 * 8, "layer4": 4 * 4}


def positions_for(layer_name, mode):
    """Output positions per image for one layer."""
    if mode == "one":
        return 1
    stage = layer_name.split(".")[0]
    if stage not in RESNET18_CIFAR_POSITIONS:
        raise SystemExit(f"No output size known for layer {layer_name!r}. Add a "
                         f"'positions' column to the layers CSV, or use "
                         f"--positions one for the old per-tile-read figures.")
    return RESNET18_CIFAR_POSITIONS[stage]


def load_layers_csv(path, positions_mode="resnet18-cifar"):
    """A 'positions' column in the CSV, when present, overrides the lookup."""
    import csv
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            if r.get("positions") not in (None, "") and positions_mode != "one":
                pos = int(float(r["positions"]))
            else:
                pos = positions_for(r["layer"], positions_mode)
            rows.append(dict(
                layer=r["layer"], M=int(r["M"]), K=int(r["K"]),
                util=float(r["cell_utilization_pct"]) / 100.0,
                snr_analog_db=float(r["snr_analog_db"]),
                snr_digital_db=float(r["snr_digital_db"]),
                positions=pos,
            ))
    return rows


def load_power_csv(path):
    """Per-layer measured array read power from ngspice_full_sweep.py."""
    import csv
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            out[r["layer"]] = float(r["power_mean_uw"]) * 1e-6
    return out


def rollup(layers, power_by_layer, tile_m, tile_k, verbose=True,
           physical_tiles=0, batch_size=1):
    """physical_tiles = 0 means FULLY WEIGHT-STATIONARY: one physical tile is
    instantiated for every logical tile in the network, all weights resident at
    once, nothing ever reloaded.

    EXCLUDED, and this matters: the energy and time to REPROGRAM a tile
    between passes. ReRAM writes are orders of magnitude more expensive than
    reads (microseconds and nanojoules per cell against nanoseconds and
    femtojoules), so a design that reloads tiles often is dominated by a term
    this model does not contain. Treat time-multiplexed numbers as an
    optimistic bound until that term is added."""
    total_tiles = 0
    total_macs = 0
    total_energy_j = 0.0
    total_time_s = 0.0
    per_layer = []
    measured_layers = 0
    tile_reads = 0.0          # tile reads per image
    tile_busy_s = 0.0         # sum over tile reads of the tile read time
    mult_energy_j = 0.0       # correction-multiply energy per image

    for L in layers:
        n_m = math.ceil(L["M"] / tile_m)
        n_k = math.ceil(L["K"] / tile_k)
        n_tiles = n_m * n_k
        d = delay_model(tile_m, tile_k, L["util"])

        p_arr = power_by_layer.get(L["layer"])
        if p_arr is None:
            # No measured power for this layer. Scale the ngspice anchor (85.8
            # uW, 32x16 tile, 41% utilisation) by cell count and utilisation,
            # and flag the layer as modelled.
            ref_uw_per_cellpair = (ASSUMPTIONS["ARRAY_REF_UW_PER_TILE"]
                                   / ASSUMPTIONS["ARRAY_REF_CELLS"])
            p_arr = (ref_uw_per_cellpair * 1e-6 * tile_m * tile_k
                     * (L["util"] / ASSUMPTIONS["ARRAY_REF_UTIL"])
                     / ASSUMPTIONS["R_SCALE"])
            measured = False
        else:
            measured = True
            measured_layers += 1

        e = energy_model(tile_m, tile_k, d["t_tile_ns"] * 1e-9, p_arr)
        pos = L.get("positions", 1)
        macs = L["M"] * L["K"] * pos
        # Every tile is read once per output position, and every M-tile's
        # partial sums are accumulated.
        layer_energy = e["e_total_pj"] * 1e-12 * n_tiles * pos
        layer_time = d["t_tile_ns"] * 1e-9 * n_m * pos
        tile_reads += n_tiles * pos
        tile_busy_s += n_tiles * pos * d["t_tile_ns"] * 1e-9
        mult_energy_j += e["e_mult_pj"] * 1e-12 * n_tiles * pos
        total_tiles += n_tiles
        total_macs += macs
        total_energy_j += layer_energy
        total_time_s += layer_time
        per_layer.append(dict(
            layer=L["layer"], M=L["M"], K=L["K"], tiles=n_tiles,
            positions=pos, macs=macs, util_pct=100 * L["util"],
            t_tile_ns=d["t_tile_ns"], layer_time_us=layer_time * 1e6,
            energy_nj=layer_energy * 1e9,
            fj_per_mac=e["fj_per_mac"], adc_energy_frac=e["adc_frac"],
            mult_energy_frac=e["mult_frac"], dac_energy_frac=e["dac_frac"],
            array_power_uw=p_arr * 1e6, power_measured=measured,
            snr_analog_db=L["snr_analog_db"],
        ))

    n_phys = total_tiles if physical_tiles <= 0 else min(physical_tiles, total_tiles)
    reuse = total_tiles / n_phys if n_phys else 1.0
    if physical_tiles > 0:
        # Serialising over fewer tiles multiplies latency by the reuse factor.
        total_time_s *= reuse
    rp = reprogram_model(total_tiles, n_phys, tile_m, tile_k, batch_size)
    if rp["energy_j"] > 0:
        rp["breakeven_batch"] = rp["energy_j"] * max(batch_size, 1) / total_energy_j
    total_energy_j += rp["energy_j"]
    total_time_s += rp["time_s"]

    area = area_model(tile_m, tile_k, n_phys)
    # Transimpedance alternative: one TIA per bitline holds the node at
    # virtual ground, so no loading and no correction multiply.
    n_tia = ASSUMPTIONS["ADCS_PER_COLUMN"] * tile_k
    p_tia_tile = n_tia * ASSUMPTIONS["TIA_POWER_UW"] * 1e-6
    tia = dict(
        tias_per_tile=n_tia,
        power_per_tile_uw=p_tia_tile * 1e6,
        area_per_tile_um2=n_tia * ASSUMPTIONS["TIA_AREA_UM2"],
        tile_area_with_tia_um2=area["tile_um2"] + n_tia * ASSUMPTIONS["TIA_AREA_UM2"],
        total_mm2_with_tia=(area["tile_um2"] + n_tia * ASSUMPTIONS["TIA_AREA_UM2"])
        * n_phys * 1e-6,
        always_on_uj=p_tia_tile * n_phys * total_time_s * 1e6,
        duty_cycled_uj=p_tia_tile * (tile_busy_s
                                     + tile_reads * ASSUMPTIONS["TIA_WAKE_NS"] * 1e-9) * 1e6,
        wake_ns=ASSUMPTIONS["TIA_WAKE_NS"],
        tile_reads=tile_reads,
        correction_multiply_uj=mult_energy_j * 1e6,
    )
    return dict(per_layer=per_layer, area=area, reprogram=rp, tia=tia,
                total_tiles=total_tiles, physical_tiles=n_phys, reuse_factor=reuse,
                total_macs=total_macs,
                total_energy_nj=total_energy_j * 1e9,
                energy_per_image_uj=total_energy_j * 1e6,
                total_time_us=total_time_s * 1e6,
                pj_per_mac=total_energy_j * 1e12 / total_macs if total_macs else float("nan"),
                tops=2.0 * total_macs / total_time_s / 1e12 if total_time_s else float("nan"),
                tops_per_w=2.0 * total_macs / total_energy_j / 1e12 if total_energy_j else float("nan"),
                tops_per_mm2=(2.0 * total_macs / total_time_s / 1e12) / area["total_mm2"]
                if total_time_s and area["total_mm2"] else float("nan"),
                measured_layers=measured_layers, total_layers=len(layers))


def print_report(R, tile_m, tile_k, layers):
    A, pl = R["area"], R["per_layer"]
    print("\n" + "=" * 92)
    print(f"FP2-E1M0 2T2R ReRAM ACCELERATOR -- AREA / POWER / DELAY")
    print(f"tile {tile_m}x{tile_k}   node {ASSUMPTIONS['TECH_F_NM']:.0f} nm   "
          f"ADC {ASSUMPTIONS['ADC_BITS']:.0f} bit   Rsense {ASSUMPTIONS['R_SENSE_OHM']:.0f} ohm   "
          f"Vread {ASSUMPTIONS['V_READ_V']:.2f} V")
    print("=" * 92)

    print(f"\n{'Layer':<24}{'tiles':>7}{'util%':>8}{'t_tile(ns)':>12}"
          f"{'E(nJ)':>10}{'fJ/MAC':>10}{'ADC%E':>8}{'P_arr(uW)':>11}{'src':>5}")
    print("-" * 92)
    for r in pl:
        print(f"{r['layer']:<24}{r['tiles']:>7}{r['util_pct']:>8.1f}{r['t_tile_ns']:>12.2f}"
              f"{r['energy_nj']:>10.2f}{r['fj_per_mac']:>10.1f}"
              f"{100*r['adc_energy_frac']:>8.1f}{r['array_power_uw']:>11.2f}"
              f"{'SIM' if r['power_measured'] else 'MOD':>5}")
    print("-" * 92)

    d = delay_model(tile_m, tile_k, np.mean([L["util"] for L in layers]))
    print(f"\nDELAY   [MODEL]")
    print(f"  bitline R_eff {d['r_eff_ohm']:.2f} ohm   C_bl {d['c_bl_ff']:.2f} fF   "
          f"tau {d['tau_ps']:.2f} ps")
    print(f"  settling {d['t_settle_ns']:.3f} ns ({100*d['settle_frac']:.1f}% of tile time)   "
          f"ADC {d['t_adc_ns']:.3f} ns")
    print(f"  tile read {d['t_tile_ns']:.3f} ns  ->  {d['tops_per_tile']:.3f} TOPS per tile")
    print(f"  whole-network latency per image (K-tiles parallel; M-tiles and "
          f"output positions serial): "
          f"{R['total_time_us']:.2f} us")

    print(f"\nAREA    [MODEL on ASSUM]   input drive: {A['input_scheme']}")
    print(f"  per tile: array {A['array_um2']:.0f} um2 ({100*A['array_frac']:.1f}%)   "
          f"ADC {A['adc_um2']:.0f} um2 ({100*A['adc_frac']:.1f}%)   "
          f"drivers {A['dac_um2']:.0f} um2 ({100*A['dac_frac']:.1f}%)   "
          f"psum {A['psum_um2']:.0f} um2   shift-add {A['shiftadd_um2']:.0f} um2")
    if ASSUMPTIONS["SENSE_SINGLE"] >= 0.5:
        sense_txt = ("single sign-weighted bitline, bipolar drive "
                     f"({ASSUMPTIONS['DRIVE_POLARITIES']:.0f} drivers/row); "
                     "one gain per column, calibration exact")
    else:
        sense_txt = "split bitlines, one gain per branch"
    ref_txt = ("per-bitline full scale" if ASSUMPTIONS["ADC_REF_PER_BITLINE"] >= 0.5
               else "shared full scale")
    print(f"  {ASSUMPTIONS['ADCS_PER_COLUMN']:.0f} ADC per column ({sense_txt}; {ref_txt})")
    print(f"  {A['cells_per_tile']} ReRAM cells/tile, {A['adc_count_per_tile']:.1f} ADC/tile "
          f"(mux {ASSUMPTIONS['COLS_PER_ADC']:.0f}:1)")
    if R.get("reuse_factor", 1.0) > 1.0:
        print(f"  {R['total_tiles']} logical tiles time-multiplexed over "
              f"{R['physical_tiles']} physical tiles (reuse {R['reuse_factor']:.1f}x) "
              f"-> {A['total_mm2']:.3f} mm2")
        print(f"  Reprogramming between passes IS now costed -- see below.")
    else:
        print(f"  {R['total_tiles']} tiles, all weights resident (fully weight-stationary) "
              f"-> {A['total_mm2']:.3f} mm2")
        if A["total_mm2"] > 100:
            print(f"  A {A['total_mm2']:.0f} mm2 die is not manufacturable at sane cost. "
                  f"Re-run with --physical-tiles to time-multiplex, or raise --tile-m.")

    print(f"\nENERGY  [SIM array + MODEL periphery]")
    src = f"{R['measured_layers']}/{R['total_layers']} layers with ngspice-measured array power"
    print(f"  source: {src}")
    one_pos = all(r.get("positions", 1) == 1 for r in pl)
    unit = ("per output position of each layer (--positions one; NOT per image)"
            if one_pos else "per image")
    print(f"  total {R['total_energy_nj']:.1f} nJ for {R['total_macs']:,} MACs "
          f"{unit} = {R['pj_per_mac']:.4f} pJ/MAC")
    adc_share = np.mean([r["adc_energy_frac"] for r in pl])
    print(f"  ADC is {100*adc_share:.1f}% of energy on average")
    E = sum(r["energy_nj"] for r in pl)
    w = lambda k: 100 * sum(r["energy_nj"] * r.get(k, 0.0) for r in pl) / E if E else 0.0
    print(f"  energy shares (weighted per image): ADC {w('adc_energy_frac'):.1f}%   "
          f"drivers {w('dac_energy_frac'):.1f}%   correction multiply "
          f"{w('mult_energy_frac'):.1f}%"
          + ("" if ASSUMPTIONS["ALPHA_BITS"] else "  (multiply NOT costed: --alpha-bits 0)"))
    T = R.get("tia")
    if T:
        print(f"\nALTERNATIVE: TIA SENSING  [MODEL on ASSUM: {ASSUMPTIONS['TIA_POWER_UW']:g} uW, "
              f"{ASSUMPTIONS['TIA_AREA_UM2']:g} um2 per TIA]  (reported, not added above)")
        print(f"  {T['tias_per_tile']:.0f} TIAs/tile, {T['power_per_tile_uw']:.0f} uW/tile; tile "
              f"{R['area']['tile_um2']:.0f} -> {T['tile_area_with_tia_um2']:.0f} um2; "
              f"network {R['area']['total_mm2']:.1f} -> {T['total_mm2_with_tia']:.1f} mm2")
        print(f"  always-on: {T['always_on_uj']:.1f} uJ/image   duty-cycled "
              f"(on during its tile's reads + {T['wake_ns']:g} ns wake): "
              f"{T['duty_cycled_uj']:.2f} uJ/image   vs compute "
              f"{R['energy_per_image_uj']:.2f} uJ/image")
        print(f"  correction multiply it would replace: "
              f"{T['correction_multiply_uj']:.2f} uJ/image")

    rp = R.get("reprogram", {})
    if rp and not rp.get("resident", True):
        print(f"\nREPROGRAMMING  [MODEL on ASSUM]  -- excluded from every "
              f"earlier version of this model")
        print(f"  {rp['cells_written']:,} cell writes per inference "
              f"({rp['reloads_per_inference']:.1f} reloads of the physical array)")
        print(f"  {rp['energy_j']*1e6:.1f} uJ and {rp['time_s']*1e3:.2f} ms per "
              f"inference at batch {R.get('batch_size',1)}")
        if rp.get("breakeven_batch") == rp.get("breakeven_batch"):
            print(f"  break-even batch (reprogram == compute): "
                  f"{rp['breakeven_batch']:,.0f} images")
            print(f"  Below that batch the array is a WRITE engine, not a "
                  f"compute engine. Batch-1 edge\n  inference cannot "
                  f"time-multiplex ReRAM; it must be fully weight-stationary, "
                  f"which is\n  what forces a denser node.")
    elif rp.get("resident"):
        print(f"\nREPROGRAMMING: none -- all weights resident, written once at "
              f"deployment.")

    print(f"\nEFFICIENCY")
    print(f"  {R['tops']:.2f} TOPS   {R['tops_per_w']:.1f} TOPS/W   "
          f"{R['tops_per_mm2']:.2f} TOPS/mm2")
    print("=" * 92)
    print("[SIM] measured by ngspice. [MODEL] closed form. [ASSUM] literature-typical "
          "placeholder -- replace with PDK data before publishing. Area and delay rest "
          "on [ASSUM]; the array power term does not.")


def sweep_m(layers, power_by_layer, tile_k, m_values=(8, 16, 32, 64, 128, 256),
            physical_tiles=0):
    print(f"\n{'tile_M':>7}{'tiles':>8}{'t_tile(ns)':>12}{'pJ/MAC':>10}{'ADC%E':>8}"
          f"{'area(mm2)':>11}{'TOPS/W':>9}{'TOPS/mm2':>10}")
    print("-" * 76)
    out = []
    for m in m_values:
        R = rollup(layers, power_by_layer, m, tile_k, verbose=False)
        d = delay_model(m, tile_k, np.mean([L["util"] for L in layers]))
        adc = np.mean([r["adc_energy_frac"] for r in R["per_layer"]])
        print(f"{m:>7}{R['total_tiles']:>8}{d['t_tile_ns']:>12.3f}{R['pj_per_mac']:>10.4f}"
              f"{100*adc:>8.1f}{R['area']['total_mm2']:>11.3f}{R['tops_per_w']:>9.1f}"
              f"{R['tops_per_mm2']:>10.2f}")
        out.append(dict(tile_m=m, tiles=R["total_tiles"], t_tile_ns=d["t_tile_ns"],
                        pj_per_mac=R["pj_per_mac"], adc_energy_frac=adc,
                        area_mm2=R["area"]["total_mm2"], tops_per_w=R["tops_per_w"],
                        tops_per_mm2=R["tops_per_mm2"]))
    print("-" * 76)
    print("Energy/MAC falls with tile_M because the ADC's fixed per-column cost amortizes "
          "over more rows. The SNR data pushes the other way (taller columns load the "
          "bitline harder). The optimal tile size is where those curves cross, which is "
          "an argument this table alone cannot settle -- pair it with a --tile-m sweep of "
          "benchmark_resnet18.py to see SNR at each M.")
    return out


# =============================================================================
# Self-test
# =============================================================================
def configure_sense(sense="split", adc_ref="shared"):
    single = sense == "single"
    ASSUMPTIONS["SENSE_SINGLE"] = 1.0 if single else 0.0
    ASSUMPTIONS["ADCS_PER_COLUMN"] = 1.0 if single else 2.0
    ASSUMPTIONS["DRIVE_POLARITIES"] = 2.0 if single else 1.0
    ASSUMPTIONS["ADC_REF_PER_BITLINE"] = 1.0 if adc_ref == "bitline" else 0.0


def self_test():
    print("=== hw_model self-test ===\n")
    ok = True

    print("[1] Dimensional sanity of the area model")
    a = area_model(32, 16, 1)
    f = F_um()
    expect_cell = ASSUMPTIONS["CELL_AREA_F2"] * f * f
    print(f"    F={ASSUMPTIONS['TECH_F_NM']} nm -> 1 cell = {expect_cell:.4f} um2 "
          f"({ASSUMPTIONS['CELL_AREA_F2']:.0f} F^2)")
    print(f"    32x16 tile: {a['cells_per_tile']} cells, array {a['array_um2']:.1f} um2, "
          f"total {a['tile_um2']:.1f} um2")
    manual = 2 * 32 * 16 * expect_cell * ASSUMPTIONS["ARRAY_PERIPHERY_OVERHEAD"]
    print(f"    array area matches hand calculation: {abs(a['array_um2']-manual) < 1e-9}")
    ok &= abs(a["array_um2"] - manual) < 1e-9
    ok &= a["cells_per_tile"] == 2 * 32 * 16

    print("\n[2] Delay: settling must scale with M, ADC term must not")
    for m in (16, 32, 64, 128):
        d = delay_model(m, 16, 0.42)
        print(f"    M={m:4d}  R_eff {d['r_eff_ohm']:6.2f} ohm  C_bl {d['c_bl_ff']:5.1f} fF  "
              f"settle {d['t_settle_ns']:.4f} ns  ADC {d['t_adc_ns']:.3f} ns")
    d1, d2 = delay_model(16, 16, 0.42), delay_model(128, 16, 0.42)
    print(f"    settling grew with M: {d2['t_settle_ns'] > d1['t_settle_ns']}")
    print(f"    ADC time independent of M: {abs(d2['t_adc_ns']-d1['t_adc_ns']) < 1e-12}")
    ok &= d2["t_settle_ns"] > d1["t_settle_ns"]
    ok &= abs(d2["t_adc_ns"] - d1["t_adc_ns"]) < 1e-12

    print("\n[3] Energy: ADC share must fall as M grows (fixed cost, more MACs)")
    prev = None
    for m in (16, 32, 64, 128, 256):
        d = delay_model(m, 16, 0.42)
        e = energy_model(m, 16, d["t_tile_ns"] * 1e-9, 50e-6)
        print(f"    M={m:4d}  {e['fj_per_mac']:8.1f} fJ/MAC   ADC {100*e['adc_frac']:5.1f}% "
              f"of energy   {e['tops_per_w']:7.1f} TOPS/W")
        if prev is not None:
            ok &= e["adc_frac"] < prev
        prev = e["adc_frac"]
    print(f"    monotonic decrease: {ok}")

    print("\n[4] Order-of-magnitude check against published analog CIM macros")
    d = delay_model(32, 16, 0.42)
    e = energy_model(32, 16, d["t_tile_ns"] * 1e-9, 50e-6)
    print(f"    this model: {e['tops_per_w']:.1f} TOPS/W at {ASSUMPTIONS['ADC_BITS']:.0f}-bit ADC")
    print(f"    published analog CIM macros mostly report 10-100 TOPS/W for low-bit")
    print(f"    weights. In range: {1 <= e['tops_per_w'] <= 1000}")
    print(f"    (In-range is a NECESSARY not sufficient check -- it catches unit errors,")
    print(f"     it does not validate the ASSUM constants.)")
    ok &= 1 <= e["tops_per_w"] <= 1000

    print("\n[5] Energy conservation: components must sum to the total")
    parts = e["e_array_pj"] + e["e_adc_pj"] + e["e_dac_pj"] + e["e_psum_pj"]
    print(f"    sum of parts {parts:.4f} pJ vs total {e['e_total_pj']:.4f} pJ")
    ok &= abs(parts - e["e_total_pj"]) < 1e-9

    print("\n[6] Per-image totals scale with output positions; ratios stay sane")
    L1 = [dict(layer="layer1.0.conv1", M=576, K=64, util=0.4,
               snr_analog_db=0.0, snr_digital_db=0.0, positions=1)]
    L2 = [dict(L1[0], positions=1024)]
    R1 = rollup(L1, {}, 128, 16, verbose=False)
    R2 = rollup(L2, {}, 128, 16, verbose=False)
    e_ok = abs(R2["total_energy_nj"] / R1["total_energy_nj"] - 1024) < 1e-6
    m_ok = R2["total_macs"] == 1024 * R1["total_macs"]
    r_ok = abs(R2["pj_per_mac"] - R1["pj_per_mac"]) < 1e-12
    print(f"    energy x1024: {e_ok}   MACs x1024: {m_ok}   "
          f"pJ/MAC unchanged for one layer: {r_ok}")
    ok &= e_ok and m_ok and r_ok
    lookup = [positions_for(n, "resnet18-cifar") for n in
              ("layer1.0.conv1", "layer2.0.downsample.0", "layer3.1.conv2",
               "layer4.0.conv1")]
    print(f"    stage lookup {lookup} (expect [1024, 256, 64, 16])")
    ok &= lookup == [1024, 256, 64, 16]

    print("\n[7] Readout modes: single halves ADC energy, doubles drive energy")
    saved = dict(ASSUMPTIONS)
    try:
        configure_sense("split", "shared")
        es = energy_model(128, 16, 10e-9, 0.0)
        as_ = area_model(128, 16, 1)
        configure_sense("single", "shared")
        e1 = energy_model(128, 16, 10e-9, 0.0)
        a1 = area_model(128, 16, 1)
        configure_sense("split", "bitline")
        ab = area_model(128, 16, 1)
    finally:
        ASSUMPTIONS.clear(); ASSUMPTIONS.update(saved)
    adc_ok = abs(e1["e_adc_pj"] - es["e_adc_pj"] / 2) < 1e-9
    dac_ok = abs(e1["e_dac_pj"] - es["e_dac_pj"] * 2) < 1e-9
    area_ok = (abs(a1["dac_um2"] - 2 * as_["dac_um2"]) < 1e-6
               and abs(a1["adc_count_per_tile"] - as_["adc_count_per_tile"] / 2) < 1e-9)
    ref_ok = ab["adc_um2"] > as_["adc_um2"]
    print(f"    ADC energy halves: {adc_ok}   drive energy doubles: {dac_ok}   "
          f"area: {area_ok}   per-bitline ref adds area "
          f"(+{ab['adc_um2'] - as_['adc_um2']:.0f} um2/tile): {ref_ok}")
    ok &= adc_ok and dac_ok and area_ok and ref_ok

    print("\n[8] Correction multiply and TIA alternative")
    saved = dict(ASSUMPTIONS)
    try:
        configure_sense("single", "shared")
        e0 = energy_model(128, 16, 12e-9, 1e-6)
        ASSUMPTIONS["ALPHA_BITS"] = 8.0
        e8 = energy_model(128, 16, 12e-9, 1e-6)
        want = 16 * ASSUMPTIONS["ADC_BITS"] * 8 * ASSUMPTIONS["MULT_PJ_PER_BIT2"]
        mult_ok = abs(e8["e_mult_pj"] - want) < 1e-12 and e0["e_mult_pj"] == 0.0
        lay = [dict(layer="l", M=1152, K=128, util=0.4, positions=64, snr_analog_db=0.0)]
        R = rollup(lay, {}, 128, 16, verbose=False)
        T = R["tia"]
        tia_ok = (0 < T["duty_cycled_uj"] < T["always_on_uj"]
                  and T["tias_per_tile"] == 16 and T["correction_multiply_uj"] > 0)
    finally:
        ASSUMPTIONS.clear(); ASSUMPTIONS.update(saved)
    print(f"    8-bit alpha multiply {e8['e_mult_pj']:.2f} pJ/tile read "
          f"({100*e8['mult_frac']:.1f}% of tile energy): {mult_ok}; duty-cycled TIA "
          f"{T['duty_cycled_uj']*1e3:.2f} nJ < always-on {T['always_on_uj']*1e3:.2f} nJ: {tia_ok}")
    ok &= mult_ok and tia_ok

    print("\n" + "=" * 60)
    print("SELF-TEST PASSED" if ok else "SELF-TEST FAILED")
    print("=" * 60)
    return 0 if ok else 1


# =============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--layers-csv", default=None,
                    help="Per-layer CSV from benchmark_resnet18.py (needs M, K, "
                         "cell_utilization_pct)")
    ap.add_argument("--power-csv", default=None,
                    help="Per-layer measured array power from ngspice_full_sweep.py. "
                         "Without it, array power is MODELLED and flagged MOD in the table.")
    ap.add_argument("--positions", default="resnet18-cifar",
                    choices=["resnet18-cifar", "one"],
                    help="Output positions per layer. 'resnet18-cifar' "
                         "(default): 1024/256/64/16 for layer1..layer4, so energy "
                         "and latency are PER IMAGE. 'one': the old behaviour, "
                         "one position per layer, kept to reproduce earlier logs.")
    ap.add_argument("--tile-m", type=int, default=32)
    ap.add_argument("--tile-k", type=int, default=16)
    ap.add_argument("--adc-bits", type=float, default=None)
    ap.add_argument("--physical-tiles", type=int, default=0,
                    help="Instantiate only N physical tiles and time-multiplex the network "
                         "over them. 0 (default) = fully weight-stationary, one physical tile "
                         "per logical tile. Reprogramming cost between passes is NOT modelled.")
    ap.add_argument("--batch-size", type=int, default=1,
                    help="Images per weight load. Only matters with "
                         "--physical-tiles: reprogramming energy is divided by "
                         "it. Batch 1 is the edge/decode case FP2 targets.")
    ap.add_argument("--alpha-bits", type=float, default=None,
                    help="Bits of the stored correction factor; costs one "
                         "ADC_BITS x alpha-bits multiply per conversion "
                         "(default 0 = not costed).")
    ap.add_argument("--tia-wake-ns", type=float, default=None,
                    help="Extra on-time of a duty-cycled TIA per tile read.")
    ap.add_argument("--r-scale", type=float, default=None,
                    help="Cell resistance multiplier (100 -> R_LRS 54.3 kohm). "
                         "Affects settling and the fallback array power; the "
                         "--power-csv must come from ngspice at the same point.")
    ap.add_argument("--r-sense", type=float, default=None,
                    help="Sense resistance, ohm (default 20).")
    ap.add_argument("--sense", default="split", choices=["split", "single"],
                    help="Readout. split (default): two bitlines, two ADCs per "
                         "column. single: one sign-weighted bitline, one ADC "
                         "per column, bipolar wordline drive (2 drivers/row). "
                         "Match analog_eval.py --sense.")
    ap.add_argument("--adc-ref", default="shared", choices=["shared", "bitline"],
                    help="ADC full-scale reference. bitline adds a reference "
                         "DAC per ADC and a trim register per converted column. "
                         "Match analog_eval.py --adc-fs-granularity bitline.")
    ap.add_argument("--adcs-per-column", type=float, default=None,
                    help="2 (default) = one ADC per bitline, required by the "
                         "gain calibration. 1 = conventional differential "
                         "sense, cheaper, calibration impossible. Use 1 for the "
                         "baseline a reviewer will ask for.")
    ap.add_argument("--parallel-dac", action="store_true",
                    help="Use a per-row multi-level DAC instead of the default "
                         "bit-serial 1-bit driver.")
    ap.add_argument("--sweep-m", action="store_true")
    ap.add_argument("--report", default=None, help="Write the full result as JSON")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                    help="Override any assumption constant, e.g. --set TECH_F_NM=28")
    args = ap.parse_args()

    for kv in args.set:
        if "=" not in kv:
            raise SystemExit(f"--set expects NAME=VALUE, got {kv!r}")
        name, val = kv.split("=", 1)
        if name not in ASSUMPTIONS:
            raise SystemExit(f"Unknown assumption {name!r}. Known: {sorted(ASSUMPTIONS)}")
        ASSUMPTIONS[name] = float(val)
    if args.adc_bits is not None:
        ASSUMPTIONS["ADC_BITS"] = args.adc_bits
    configure_sense(args.sense, args.adc_ref)
    if args.r_scale is not None:
        ASSUMPTIONS["R_SCALE"] = args.r_scale
    if args.alpha_bits is not None:
        ASSUMPTIONS["ALPHA_BITS"] = args.alpha_bits
    if args.tia_wake_ns is not None:
        ASSUMPTIONS["TIA_WAKE_NS"] = args.tia_wake_ns
    if args.r_sense is not None:
        ASSUMPTIONS["R_SENSE_OHM"] = args.r_sense
    if args.adcs_per_column is not None:
        ASSUMPTIONS["ADCS_PER_COLUMN"] = args.adcs_per_column
    if args.parallel_dac:
        ASSUMPTIONS["INPUT_SCHEME_BITSERIAL"] = 0.0

    if args.self_test:
        raise SystemExit(self_test())
    if not args.layers_csv:
        raise SystemExit("Need --layers-csv (or --self-test). See --help.")

    layers = load_layers_csv(args.layers_csv, args.positions)
    power_by_layer = load_power_csv(args.power_csv) if args.power_csv else {}
    if args.power_csv:
        print(f"Loaded ngspice-measured array power for {len(power_by_layer)} layers.")
        # The sweep records power for whatever tile height it ran at.
        if args.tile_m != 32:
            print(f"  NOTE: ngspice_full_sweep defaults to --tile-m 32. If that "
                  f"CSV was produced at a different tile height than the "
                  f"--tile-m {args.tile_m} requested here, the array term is off "
                  f"by the cell-count ratio ({args.tile_m/32:.0f}x). Re-run the "
                  f"sweep with --tile-m {args.tile_m} to remove the caveat.",
                  file=sys.stderr)
    else:
        print("WARNING: no --power-csv. The array term falls back to an "
              "empirical scaling of this project's measured 32x16 tile, which "
              "is anchored to simulation but not to this configuration. Pass "
              "--power-csv ngspice_full_summary.csv for a measured array term.",
              file=sys.stderr)

    if args.sweep_m:
        sweep = sweep_m(layers, power_by_layer, args.tile_k,
                        physical_tiles=args.physical_tiles)
        if args.report:
            with open(args.report, "w") as f:
                json.dump(dict(assumptions=ASSUMPTIONS, sweep_m=sweep), f, indent=2)
            print(f"\nWrote {args.report}")
        return

    R = rollup(layers, power_by_layer, args.tile_m, args.tile_k,
               physical_tiles=args.physical_tiles, batch_size=args.batch_size)
    R["batch_size"] = args.batch_size
    print_report(R, args.tile_m, args.tile_k, layers)

    if args.report:
        with open(args.report, "w") as f:
            json.dump(dict(assumptions=ASSUMPTIONS, tile_m=args.tile_m,
                           tile_k=args.tile_k, result=R), f, indent=2, default=float)
        print(f"\nWrote {args.report}")


if __name__ == "__main__":
    main()
