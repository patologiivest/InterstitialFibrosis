"""Statistical analyses of the manuscript, from the combined report of FibrosisReport.py and a table of reference data.

Run `python FibrosisStatistics.py --help` for the options and see README.md for the columns of the reference table."""
import argparse
from pathlib import Path

import pandas as pd
import yaml

from Utils import statistics as st

CLINICAL = ["creatinine_umol_l", "age", "sex"]


def load(estimates, reference, cfg):
    e = pd.read_csv(estimates, float_precision="round_trip", dtype={"image": str})
    r = pd.read_csv(reference, float_precision="round_trip", dtype={"image": str})
    for name, t, needed in (("estimates", e, ["image", *st.CONDITIONS]), ("reference", r, ["image", "grade", "points_fibrosis", "points_cortex"])):
        missing = [c for c in needed if c not in t]
        if missing:
            raise ValueError(f"The {name} table lacks the column(s): {', '.join(missing)}")
        if t.image.duplicated().any():
            raise ValueError(f"The {name} table has an image more than once")
        if t[needed].isna().any().any():
            raise ValueError(f"The {name} table has empty cells in the required columns")
    if set(e.image) != set(r.image):
        raise ValueError(f"{len(set(e.image) ^ set(r.image))} image name(s) are in only one of the two tables")
    d = r.merge(e, on="image", validate="one_to_one")  # row order of the reference table
    unknown = set(d.grade) - set(cfg["grades"])
    if unknown:
        raise ValueError(f"Unknown grade(s): {', '.join(map(str, unknown))}. Expected: {', '.join(cfg['grades'])}")
    if d.grade.value_counts().reindex(cfg["grades"], fill_value=0).min() < 2:
        raise ValueError("Every grade needs at least two biopsies")
    d["grade_code"] = d.grade.map({g: i for i, g in enumerate(cfg["grades"])})
    d["reference"] = 100 * d.points_fibrosis / d.points_cortex
    if set(CLINICAL) <= set(d):
        if d[CLINICAL].isna().any().any() or not d.sex.isin(["F", "M"]).all():
            raise ValueError("creatinine_umol_l, age and sex must be complete, and sex must be F or M")
        d["egfr_ckdepi2021"] = [st.egfr_ckd_epi_2021(*t) for t in zip(d.creatinine_umol_l, d.age, d.sex)]
    return d


def run(d, cfg, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    K, G, alpha = st.CONDITIONS, cfg["grades"], cfg["alpha"]
    T = {"cohort_summary": st.cohort_summary(d, G), "descriptive_statistics": st.descriptives(d, K, G), "paired_tests": st.paired_tests(d)}
    T["grade_correlation_anova"], T["grade_tukey_hsd"] = st.grade_analysis(d, K, G, alpha)
    T["point_counting_agreement"] = st.agreement(d, K)
    if "egfr_ckdepi2021" in d:
        T["clinical_correlations"] = st.clinical_correlations(d, K, cfg["adult_age"])
    T["exploratory_exclusion_effects"] = st.bootstrap_exclusion_effects(d, **cfg["bootstrap"])
    if {"sd_after_offset", "rg_after_offset"} <= set(d):
        T["sensitivity_tubule_offset"], T["sensitivity_tubule_offset_tukey_hsd"] = st.tubule_offset_sensitivity(d, G, alpha)
    for name, t in T.items():
        t.to_csv(output / f"{name}.csv", index=False)
    return T


def main():
    p = argparse.ArgumentParser(prog="FibrosisStatistics", description="Statistical analyses of the manuscript.")
    p.add_argument("--estimates", required=True, help="FibrosisReport.csv, made with --method both")
    p.add_argument("--reference", required=True, help="CSV with point counts, grades and, optionally, clinical data")
    p.add_argument("--output", required=True, help="output folder")
    p.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    a = p.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))["statistics"]
    d = load(a.estimates, a.reference, cfg)
    T = run(d, cfg, a.output)
    print(f"{len(d)} biopsies; {len(T)} tables written to {a.output}")
    for skipped, name in (("clinical_correlations", "creatinine_umol_l, age and sex in the reference table"), ("sensitivity_tubule_offset", "a report made with --tubule_offset_px")):
        if skipped not in T:
            print(f"Not calculated: {skipped} (needs {name})")


if __name__ == "__main__":
    main()
