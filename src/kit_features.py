"""Per-(cell, check-up) feature construction for the KIT triplicate grid.

Timing rule (verified in scripts/build_kit_features.py): every EIS sweep and every
pulse of check-up campaign j is recorded AFTER the CHECKUP_RT discharge that defines
Q_CU(j).  So the diagnostics that are strictly available before the check-up-k
discharge are those of campaign k-1.  Every feature below is taken from campaign
k-1 or from the aging cycles that ran between campaign k-1 and check-up k.

Three declared feature sets:
  A  design covariates + clock + Q_CU(0) + impedance + pulse resistance +
     efficiency / OCV / temperature.  No charge, energy, duration or cycle-count
     quantity appears, because at a fixed C-rate those are capacity proxies.
  B  A + strictly causal cumulative throughput, its first difference, cycle counts
     and durations.  This is the set the Oxford EFC shortcut would live in.
  C  B + the lagged check-up capacity itself (SOH(k-1)).  Autoregressive upper
     bound, not a benchmark result.
"""

import numpy as np
import pandas as pd

DESIGN = ["age_type", "age_temp", "age_soc", "age_chg_rate", "age_dischg_rate",
          "age_profile", "V_max_cyc_V", "V_min_cyc_V"]
EIS_SOC = [10, 50, 90]
PLS_SOC = [10, 50, 90]
SPEC_F = [1000.0, 100.0, 10.0, 1.0, 0.1]

EOC_COLS = ["timestamp_s", "cyc_condition", "cyc_charged", "delta_q_dischg_Ah",
            "coulomb_efficiency", "energy_efficiency", "ocv_est_start_V",
            "ocv_est_end_V", "soc_est_start", "soc_est_end", "t_start_degC",
            "t_end_degC", "cyc_duration_s", "num_cycles_op", "num_cycles_checkup",
            "total_q_dischg_cyc_OT_Ah", "total_q_dischg_sum_Ah"]
EIS_COLS = ["timestamp_s", "cyc_charged", "is_rt", "soc_nom", "valid",
            "z_ref_init_mOhm", "z_ref_now_mOhm", "ocv_est_avg_V", "t_avg_degC",
            "freq_Hz", "z_re_comp_mOhm", "z_im_comp_mOhm"]
PLS_COLS = ["timestamp_s", "is_rt", "soc_nom", "t_avg_degC",
            "r_ref_10ms_mOhm", "r_ref_1s_mOhm", "uptime_ticks"]


def _campaign(ts, t_cu):
    """Index of the check-up whose discharge most recently preceded each timestamp."""
    return np.searchsorted(t_cu, ts, side="right") - 1


def eis_features(eis, t_cu):
    """One row per campaign index. RT sweeps only, valid only."""
    d = eis[(eis.is_rt == 1) & (eis.valid == 1)].copy()
    d["camp"] = _campaign(d.timestamp_s.to_numpy(), t_cu)
    d = d[d.camp >= 0]
    scal = d.drop_duplicates(["timestamp_s"])

    out = {}
    # scalar reference impedance + OCV at three SOC levels (last sweep of the campaign)
    for soc in EIS_SOC:
        s = scal[scal.soc_nom == soc].drop_duplicates("camp", keep="last").set_index("camp")
        out[f"eis_z_s{soc}"] = s.z_ref_now_mOhm
        out[f"eis_zratio_s{soc}"] = s.z_ref_now_mOhm / s.z_ref_init_mOhm
        out[f"eis_ocv_s{soc}"] = s.ocv_est_avg_V
    out["eis_t_degC"] = scal.groupby("camp").t_avg_degC.mean()

    # spectrum at 50 % SOC
    sp = d[d.soc_nom == 50]
    last_ts = sp.drop_duplicates("timestamp_s").drop_duplicates("camp", keep="last")
    sp = sp[sp.timestamp_s.isin(last_ts.timestamp_s)].merge(
        last_ts[["timestamp_s", "camp"]].rename(columns={"camp": "camp_"}), on="timestamp_s")
    for f in SPEC_F:
        r = sp[np.isclose(sp.freq_Hz, f)].set_index("camp_")
        out[f"eis_re_{f:g}Hz"] = r.z_re_comp_mOhm
        if f in (1.0,):
            out[f"eis_im_{f:g}Hz"] = r.z_im_comp_mOhm
    out["eis_im_min"] = sp.groupby("camp_").z_im_comp_mOhm.min()

    tab = pd.DataFrame(out)
    # growth relative to the cell's own campaign 0
    if 0 in tab.index:
        base = tab.loc[0]
        for c in ["eis_re_1000Hz", "eis_re_1Hz", "eis_re_0.1Hz", "eis_im_min"]:
            if c in tab:
                tab[c + "_grow"] = tab[c] / base[c]
    return tab


def pls_features(pls, t_cu):
    d = pls[pls.is_rt == 1].drop_duplicates(["uptime_ticks", "soc_nom"]).copy()
    d["camp"] = _campaign(d.timestamp_s.to_numpy(), t_cu)
    d = d[d.camp >= 0]
    out = {}
    for soc in PLS_SOC:
        s = d[d.soc_nom == soc].drop_duplicates("camp", keep="last").set_index("camp")
        out[f"pls_r10ms_s{soc}"] = s.r_ref_10ms_mOhm
        out[f"pls_r1s_s{soc}"] = s.r_ref_1s_mOhm
    out["pls_t_degC"] = d.groupby("camp").t_avg_degC.mean()
    tab = pd.DataFrame(out)
    if 0 in tab.index:
        base = tab.loc[0]
        for c in ["pls_r10ms_s50", "pls_r1s_s50"]:
            tab[c + "_grow"] = tab[c] / base[c]
    return tab


def eoc_features(eoc, t_cu):
    """Check-up-campaign scalars (campaign j) and aging-cycle aggregates in
    the window (t_cu[j], t_cu[j+1]]; both are indexed by campaign j."""
    cu = eoc[(eoc.cyc_condition == 2) & (eoc.cyc_charged == 0)].copy()
    cu["camp"] = np.arange(len(cu))
    cu = cu.set_index("camp")
    out = pd.DataFrame({
        "cu_ce": cu.coulomb_efficiency,
        "cu_ee": cu.energy_efficiency,
        "cu_ocv_start": cu.ocv_est_start_V,
        "cu_ocv_end": cu.ocv_est_end_V,
        "cu_soc_start": cu.soc_est_start,
        "cu_soc_end": cu.soc_est_end,
        "cu_t_start": cu.t_start_degC,
        # set B / C only
        "cu_dur_s": cu.cyc_duration_s,
        "cu_q_Ah": -cu.delta_q_dischg_Ah,
        "cu_thru_cyc_Ah": cu.total_q_dischg_cyc_OT_Ah,
        "cu_thru_sum_Ah": cu.total_q_dischg_sum_Ah,
        "cu_ncyc_op": cu.num_cycles_op,
    })

    # The last state recorded strictly BEFORE the NEXT check-up's discharge, i.e.
    # everything a predictor of SOH(j+1) may causally see. This is the strict
    # analogue of Oxford's causal EFC and it is what the shortcut test needs.
    pre = eoc[eoc.timestamp_s < t_cu[-1]].copy() if len(t_cu) > 1 else eoc.iloc[:0].copy()
    if len(pre):
        nxt = np.searchsorted(t_cu, pre.timestamp_s.to_numpy(), side="left")  # 1..len-1
        pre["camp"] = nxt - 1
        pre = pre[pre.camp >= 0]
        last = pre.sort_values("timestamp_s").groupby("camp").last()
        out["pre_thru_cyc_Ah"] = last.total_q_dischg_cyc_OT_Ah
        out["pre_thru_sum_Ah"] = last.total_q_dischg_sum_Ah
        out["pre_ncyc_op"] = last.num_cycles_op

    ag = eoc[(eoc.cyc_condition == 1) & (eoc.cyc_charged == 0)].copy()
    if len(ag):
        ag["camp"] = _campaign(ag.timestamp_s.to_numpy(), t_cu)
        ag = ag[ag.camp >= 0]
        g = ag.groupby("camp")
        agg = pd.DataFrame({
            "cyc_ce": g.coulomb_efficiency.mean(),
            "cyc_ee": g.energy_efficiency.mean(),
            "cyc_ocv_start": g.ocv_est_start_V.mean(),
            "cyc_ocv_end": g.ocv_est_end_V.mean(),
            "cyc_soc_start": g.soc_est_start.mean(),
            "cyc_soc_end": g.soc_est_end.mean(),
            "cyc_t_start": g.t_start_degC.mean(),
            # set B only
            "cyc_n": g.size(),
            "cyc_q_dischg": -g.delta_q_dischg_Ah.mean(),
            "cyc_dur_s": g.cyc_duration_s.mean(),
        })
        out = out.join(agg, how="left")
    else:
        for c in ["cyc_ce", "cyc_ee", "cyc_ocv_start", "cyc_ocv_end", "cyc_soc_start",
                  "cyc_soc_end", "cyc_t_start", "cyc_n", "cyc_q_dischg", "cyc_dur_s"]:
            out[c] = np.nan
        out["cyc_n"] = 0.0
    return out


# ---- feature-set membership -------------------------------------------------

SET_B_ONLY = ["cu_dur_s", "cu_thru_cyc_Ah", "cu_thru_sum_Ah", "cu_ncyc_op",
              "cyc_n", "cyc_q_dischg", "cyc_dur_s",
              "d_thru_cyc_Ah", "d_thru_sum_Ah", "d_ncyc_op", "efc", "d_efc",
              "pre_thru_cyc_Ah", "pre_thru_sum_Ah", "pre_ncyc_op",
              "d_pre_thru_cyc_Ah", "d_pre_thru_sum_Ah", "d_pre_ncyc_op", "pre_efc"]
SET_C_ONLY = ["soh_lag1", "d_soh_lag"]
NEVER = ["cu_q_Ah"]


def feature_columns(tab, feature_set):
    drop = set(NEVER) | {"cell", "parameter_id", "checkup_index", "soh", "q_cu_Ah",
                         "camp", "t_cu_s"}
    if feature_set == "D":
        # design covariates + clock + Q_CU(0)
        return ["elapsed_days", "q_ref_Ah"] + DESIGN
    if feature_set == "A":
        drop |= set(SET_B_ONLY) | set(SET_C_ONLY)
    elif feature_set == "B":
        drop |= set(SET_C_ONLY)
    elif feature_set != "C":
        raise ValueError(feature_set)
    return [c for c in tab.columns if c not in drop]
