"""Feature extraction for NASA PCoE and CALCE CS2, harmonised with the Oxford pipeline.

Same 3-feature target set where the data supports it:
    efc     equivalent full cycles, CAUSAL (throughput available *before* the
            cycle's discharge capacity is measured)
    ic_peak max dQ/dV on the constant-current charge segment
    t_mean  mean measured cell temperature over charge + discharge

Target: soh_pct = 100 * Q_discharge / Q_nominal.

Deviation from `oxford_build_features.py`, deliberate: Oxford's EFC accumulates the
current cycle's discharge charge, which is the target up to a constant, so
EFC(k) - EFC(k-1) exposes it to any model that can difference consecutive rows
(i.e. every sequence model). Here EFC stops at the charge half of cycle k.
`efc_incl` reproduces the Oxford convention for a sensitivity run.
"""

import numpy as np
from scipy.signal import savgol_filter


def longest_run(mask):
    """Index slice of the longest contiguous True run in `mask` (empty if none)."""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return slice(0, 0)
    breaks = np.flatnonzero(np.diff(idx) > 1)
    starts = np.r_[0, breaks + 1]
    ends = np.r_[breaks, len(idx) - 1]
    b = int(np.argmax(ends - starts))
    return slice(idx[starts[b]], idx[ends[b]] + 1)


def ic_peak_from_cc(t, v, q, dt, sg_window, sg_poly, v_lo, v_hi, mask_cc=None):
    """max(dQ/dV) on a uniform `dt` grid with Savitzky-Golay smoothing of voltage.

    t seconds, v volts, q cumulative charge in the cycle (Ah or mAh; the unit of
    the returned peak follows q). `mask_cc` selects the constant-current phase on
    the raw samples; the CV tail must be excluded because dV/dt -> 0 there and
    dQ/dV diverges. Only the LONGEST CONTIGUOUS stretch of
    (constant current AND v <= v_hi) is used, so a rest step or a CV plateau can
    never be bridged by the interpolation.
    """
    m = np.ones(len(t), bool) if mask_cc is None else np.asarray(mask_cc, bool)
    s = longest_run(m & (v <= v_hi))
    t, v, q = t[s], v[s], q[s]
    if len(t) < 5 or t[-1] <= t[0]:
        return np.nan
    grid = np.arange(t[0], t[-1], dt)
    if len(grid) < sg_window or sg_window <= sg_poly:
        return np.nan
    vg = np.interp(grid, t, v)
    qg = np.interp(grid, t, q)
    vs = savgol_filter(vg, sg_window, sg_poly)
    dv = np.gradient(vs, dt)
    dq = np.gradient(qg, dt)
    with np.errstate(divide="ignore", invalid="ignore"):
        ic = dq / dv
    m = (vs >= v_lo) & (vs <= v_hi) & np.isfinite(ic) & (dv > 0) & (ic > 0)
    return float(np.max(ic[m])) if m.any() else np.nan


def ic_peak_vgrid(v, q, dv_grid, sg_window, sg_poly, v_lo, v_hi, mask_cc=None):
    """max(dQ/dV) on a uniform VOLTAGE grid — the standard ICA construction.

    Same inputs as `ic_peak_from_cc` minus time. Q is interpolated against V on a
    `dv_grid`-spaced voltage axis, smoothed with Savitzky-Golay, then differenced.
    Immune to logging-rate changes and to single-sample voltage stalls, both of
    which make the time-domain quotient dq/dt / dv/dt diverge.
    """
    m = np.ones(len(v), bool) if mask_cc is None else np.asarray(mask_cc, bool)
    s = longest_run(m & (v <= v_hi))
    v, q = np.asarray(v[s], float), np.asarray(q[s], float)
    if len(v) < 5:
        return np.nan
    v = np.maximum.accumulate(v)                 # CC charge voltage is monotone
    keep = np.r_[True, np.diff(v) > 0]
    v, q = v[keep], q[keep]
    lo, hi = max(v[0], v_lo), min(v[-1], v_hi)
    if len(v) < 5 or hi - lo < 20 * dv_grid:
        return np.nan
    grid = np.arange(lo, hi, dv_grid)
    if len(grid) < sg_window or sg_window <= sg_poly:
        return np.nan
    qg = savgol_filter(np.interp(grid, v, q), sg_window, sg_poly)
    ic = np.gradient(qg, dv_grid)
    return float(np.max(ic)) if np.isfinite(ic).all() else float(np.nanmax(ic))


def trapz_ah(t, i):
    """Integral of |I| dt in amp-hours; t in seconds, i in amps.

    Non-finite samples are dropped: a handful of NASA charge cycles carry NaN in
    `Current_measured`, and because EFC is cumulative a single NaN would
    otherwise poison every later row of that cell.
    """
    t, i = np.asarray(t, float), np.asarray(i, float)
    m = np.isfinite(t) & np.isfinite(i)
    if m.sum() < 2:
        return 0.0
    return float(np.trapezoid(np.abs(i[m]), t[m]) / 3600.0)
