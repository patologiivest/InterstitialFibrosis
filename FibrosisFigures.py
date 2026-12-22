"""Figures 3, 4 and 5 of the manuscript, from the same two tables as FibrosisStatistics.py.

Run `python FibrosisFigures.py --help` for the options and see README.md for the input tables."""
import argparse
from pathlib import Path

import yaml

from FibrosisStatistics import load
from Utils import figures


def run(d, cfg, output, dpi=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    d = d.sort_values(["grade_code", "reference"], kind="stable").reset_index(drop=True)  # order of the biopsies in Figure 3a
    names = ["Figure3", "Figure4"]
    figures.figure3(d, cfg["grades"], output / "Figure3", dpi)
    figures.figure4(d, output / "Figure4", dpi)
    if "egfr_ckdepi2021" in d:
        adults = d[d.age >= cfg["adult_age"]]
        seed = cfg["bootstrap"]["seed"]
        figures.figure5(d, adults, output / "Figure5", seed, dpi)
        names.append("Figure5")
        if len(adults) < len(d):
            figures.figure5(d, d, output / "Figure5_sensitivity_all_patients", seed, dpi)
            names.append("Figure5_sensitivity_all_patients")
    return names


def main():
    p = argparse.ArgumentParser(prog="FibrosisFigures", description="Figures 3, 4 and 5 of the manuscript.")
    p.add_argument("--estimates", required=True, help="FibrosisReport.csv, made with --method both")
    p.add_argument("--reference", required=True, help="the reference table of FibrosisStatistics.py")
    p.add_argument("--output", required=True, help="output folder")
    p.add_argument("--dpi", type=int, help="resolution of the PNG files (default: that of the manuscript, 600, 900 and 300)")
    p.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    a = p.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))["statistics"]
    names = run(load(a.estimates, a.reference, cfg), cfg, a.output, a.dpi)
    print(f"Written to {a.output} (PNG, PDF, SVG): {', '.join(names)}")
    if "Figure5" not in names:
        print("Not drawn: Figure5 (needs creatinine_umol_l, age and sex in the reference table)")


if __name__ == "__main__":
    main()
