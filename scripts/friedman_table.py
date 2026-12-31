"""Friedman tests of model ranks with the Iman-Davenport F approximation (Table 5 of the article).

Reads stored results only. Writes outputs/friedman_table.csv.
"""
from pathlib import Path

import pandas as pd
from scipy.stats import f, friedmanchisquare

from run_significance_tests import KADEM

OUT = Path(__file__).resolve().parents[1] / "outputs"


def row(name, methods, units, chi2):
    df = methods - 1
    stat = (units - 1) * chi2 / (units * df - chi2)
    return dict(matrix=name, methods=methods, units=units, friedman_chi2=chi2,
                iman_davenport_F=stat, p=f.sf(stat, df, df * (units - 1)))


def main():
    kit = pd.read_csv(OUT / "kit_stats_friedman_A_N0.csv").iloc[0]
    rows = [row("KIT", int(kit.k), int(kit.N), kit.chi2_F)]
    small = pd.read_csv(OUT / "small_common_rows_statistics.csv")
    for dataset, name in [("oxford", "Oxford"), ("nasa4", "NASA-4"),
                          ("nasart", "NASA-RT"), ("calce", "CALCE")]:
        arm = "grouped_inner" if dataset == "oxford" else "stored"
        s = small[(small.dataset == dataset) & (small.arm == arm) &
                  small.subset.eq("common_idx_ge_4")].iloc[0]
        rows.append(row(name, int(s.n_models), int(s.n_cells), s.friedman_chi2))
    chi2, _ = friedmanchisquare(*KADEM.to_numpy())
    rows.append(row("Published Oxford frameworks", *KADEM.shape, chi2))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "friedman_table.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
