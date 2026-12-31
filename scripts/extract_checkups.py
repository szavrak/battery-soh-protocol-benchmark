"""Extract the per-cell check-up capacity series from the KIT cell_eocv2 files.

One row per (cell, check-up). The check-up is the standardised room-temperature
capacity measurement (cyc_condition == 2 == CHECKUP_RT, 4.2 V -> 2.5 V at 1 A for
every cell regardless of aging condition), so it is the only capacity measurement
that is directly comparable across the 76 aging protocols.

Writes to ~/battery-data/kit/derived/.
"""
import glob
import os
import re

import pandas as pd

KIT = os.path.expanduser("~/battery-data/kit/extracted")
OUT = os.path.expanduser("~/battery-data/kit/derived")

EOC_COLS = [
    "timestamp_s", "cyc_condition", "cyc_charged", "cap_aged_est_Ah", "soh_cap",
    "delta_q_dischg_Ah", "num_cycles_op", "num_cycles_checkup",
    "total_q_dischg_sum_Ah", "total_q_dischg_cyc_OT_Ah",
    "v_max_target_V", "v_min_target_V", "i_dischg_min_A", "t_start_degC",
]
CELL_ID_RE = re.compile(r"P(\d+)_(\d+)_S(\d+)_C(\d+)")


def read_cfg():
    rows = []
    for f in sorted(glob.glob(f"{KIT}/cfg/cell_cfg_P*.csv")):
        d = pd.read_csv(f, sep=";")
        assert len(d) == 1, f
        r = d.iloc[0].to_dict()
        pid, pnr, sl, ch = CELL_ID_RE.search(os.path.basename(f)).groups()
        r["cell"] = f"P{pid}_{pnr}_S{sl}_C{ch}"
        r["fname_parameter_id"] = int(pid)
        r["fname_parameter_nr"] = int(pnr)
        rows.append(r)
    cfg = pd.DataFrame(rows)
    # re-confirm the documented filename <-> column agreement
    assert (cfg.fname_parameter_id == cfg.parameter_id).all()
    assert (cfg.fname_parameter_nr == cfg.parameter_nr).all()
    return cfg


def read_checkups(cell):
    f = f"{KIT}/cell_eocv2/cell_eocv2_{cell}.csv"
    d = pd.read_csv(f, sep=";", usecols=EOC_COLS)
    # the discharge half of each room-temperature check-up
    cu = d[(d.cyc_condition == 2) & (d.cyc_charged == 0)].copy()
    cu["cell"] = cell
    cu["q_cu_dischg_Ah"] = -cu.delta_q_dischg_Ah
    return cu


def main():
    os.makedirs(OUT, exist_ok=True)
    cfg = read_cfg()
    cfg.to_parquet(f"{OUT}/cell_cfg.parquet")
    print(f"cfg: {len(cfg)} cells, {cfg.parameter_id.nunique()} parameter_ids")
    print(cfg.parameter_id.value_counts().value_counts().to_dict(),
          "= {cells per protocol: n protocols}")

    frames = [read_checkups(c) for c in cfg.cell]
    cu = pd.concat(frames, ignore_index=True)
    cu.to_parquet(f"{OUT}/checkups.parquet")
    print(f"checkups: {len(cu)} rows over {cu.cell.nunique()} cells")


if __name__ == "__main__":
    main()
