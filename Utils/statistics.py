"""Statistical analyses of the revised manuscript. Fibrosis values are % of cortex; differences are estimate - reference, in percentage points.

Conditions: sd = stain deconvolution, rg = red-minus-green; before / after exclusion of glomeruli and tubules."""
import numpy as np
import pandas as pd
from scipy import stats

METHODS = {"sd": "Stain deconvolution", "rg": "Red-minus-green"}
CONDITIONS = [f"{m}_{s}" for m in METHODS for s in ("before", "after")]


def egfr_ckd_epi_2021(creatinine_umol_l, age, sex):
    """2021 CKD-EPI creatinine equation (Inker et al. 2021), mL/min/1.73 m2. sex: 'F' or 'M'."""
    s = creatinine_umol_l / 88.4
    k, a, f = (.7, -.241, 1.012) if sex == "F" else (.9, -.302, 1.)
    return 142 * min(s / k, 1) ** a * max(s / k, 1) ** -1.2 * .9938 ** age * f


def descriptives(d, conditions, grades):
    groups = [("All", d)] + [(g, d[d.grade == g]) for g in grades]
    return pd.DataFrame([dict(group=g, condition=k, n=len(y), mean=y[k].mean(), sd=y[k].std(ddof=1), median=y[k].median(), min=y[k].min(), max=y[k].max())
                         for g, y in groups for k in conditions + ["reference"]])


def cohort_summary(d, grades):
    rows = [dict(item=f"n {g}", value=int((d.grade == g).sum())) for g in grades]
    for c in ("creatinine_umol_l", "cortex_area_mm2", "age"):
        if c in d and d[c].notna().all():
            rows += [dict(item=f"{c} {k}", value=v) for k, v in (("mean", d[c].mean()), ("sd", d[c].std(ddof=1)), ("median", d[c].median()), ("min", d[c].min()), ("max", d[c].max()))]
    return pd.DataFrame(rows)


def paired_tests(d):
    """Two-sided paired t-tests between methods and between before and after."""
    rows = []
    for a, b in (("sd_before", "rg_before"), ("sd_after", "rg_after"), ("sd_before", "sd_after"), ("rg_before", "rg_after")):
        t = stats.ttest_rel(d[a], d[b])
        ci = t.confidence_interval()
        rows.append(dict(condition1=a, condition2=b, n=len(d), mean_difference=(d[a] - d[b]).mean(), ci95_low=ci.low, ci95_high=ci.high, t=t.statistic, df=t.df, p=t.pvalue))
    return pd.DataFrame(rows)


def grade_analysis(d, conditions, grades, alpha):
    """Spearman correlation with grade and one-way ANOVA; Tukey HSD for every pair of grades."""
    A, T = [], []
    for k in conditions + ["reference"]:
        s = stats.spearmanr(d.grade_code, d[k])
        row = dict(condition=k, n=len(d), spearman_rho=s.statistic, spearman_p=s.pvalue)
        if k != "reference":
            groups = [d.loc[d.grade == g, k].to_numpy() for g in grades]
            f = stats.f_oneway(*groups)
            row |= dict(anova_F=f.statistic, anova_df1=len(grades) - 1, anova_df2=len(d) - len(grades), anova_p=f.pvalue)
            h = stats.tukey_hsd(*groups)
            ci = h.confidence_interval(1 - alpha)
            for i in range(len(grades)):
                for j in range(i + 1, len(grades)):
                    T.append(dict(condition=k, group1=grades[i], group2=grades[j], mean_difference_group2_minus_group1=h.statistic[j, i], p_adjusted=h.pvalue[j, i], ci_low=ci.low[j, i], ci_high=ci.high[j, i], reject=bool(h.pvalue[j, i] < alpha)))
        A.append(row)
    return pd.DataFrame(A), pd.DataFrame(T)


def agreement(d, conditions):
    """Spearman correlation, regression line and Bland-Altman analysis (sample SD) against the point-counting reference."""
    rows, n = [], len(d)
    for k in conditions:
        s, l = stats.spearmanr(d.reference, d[k]), stats.linregress(d.reference, d[k])
        x = np.asarray(d[k] - d.reference)
        m, sd = x.mean(), x.std(ddof=1)
        lo, hi = m - 1.96 * sd, m + 1.96 * sd
        t = stats.t.ppf(.975, n - 1)
        se, se_limit = sd / np.sqrt(n), np.sqrt(sd * sd * (1 / n + 1.96 ** 2 / (2 * (n - 1))))
        rows.append(dict(condition=k, n=n, spearman_rho=s.statistic, spearman_p=s.pvalue, slope=l.slope, intercept=l.intercept, mean_signed_difference=m, bias_ci95_low=m - t * se, bias_ci95_high=m + t * se,
                         p_bias_zero=stats.ttest_1samp(x, 0).pvalue, sd_of_differences=sd, loa_low=lo, loa_high=hi, loa_low_ci95_low=lo - t * se_limit, loa_low_ci95_high=lo + t * se_limit,
                         loa_high_ci95_low=hi - t * se_limit, loa_high_ci95_high=hi + t * se_limit, mean_absolute_error=np.abs(x).mean(), root_mean_squared_error=np.sqrt((x ** 2).mean())))
    return pd.DataFrame(rows)


def clinical_correlations(d, conditions, adult_age):
    """Spearman correlation with creatinine (all) and eGFR (adults: primary; all: exploratory sensitivity analysis)."""
    adults = d[d.age >= adult_age]
    rows = []
    for variable, y, cohort, role in (("creatinine_umol_l", d, "all", "primary"), ("egfr_ckdepi2021", adults, "adults", "primary"), ("egfr_ckdepi2021", d, "all", "sensitivity")):
        for k in conditions:
            s = stats.spearmanr(y[variable], y[k])
            rows.append(dict(variable=variable, cohort=cohort, role=role, condition=k, n=len(y), spearman_rho=s.statistic, spearman_p=s.pvalue))
    return pd.DataFrame(rows)


def _rho(x, y):
    """Spearman along the last axis, average ranks; NaN when either variable is constant."""
    a, b = stats.rankdata(x, axis=-1), stats.rankdata(y, axis=-1)
    a, b = a - a.mean(-1, keepdims=True), b - b.mean(-1, keepdims=True)
    q = np.sqrt((a * a).sum(-1) * (b * b).sum(-1))
    return np.where(q > 0, (a * b).sum(-1) / np.where(q > 0, q, 1), np.nan)


def _metrics(y, r):
    e = y - r
    m, s = e.mean(-1), e.std(-1, ddof=1)
    return {"Spearman rho": _rho(y, r), "Mean signed difference": m, "Absolute value of mean signed difference": np.abs(m), "Mean absolute error": np.abs(e).mean(-1),
            "Root mean squared error": np.sqrt((e ** 2).mean(-1)), "SD of signed differences": s, "Lower limit of agreement": m - 1.96 * s, "Upper limit of agreement": m + 1.96 * s,
            "Width of limits of agreement": 3.92 * s}


def bootstrap_exclusion_effects(d, seed, replicates):
    """EXPLORATORY: change (after - before) in agreement with the reference. Whole biopsies are resampled in pairs; percentile 95 % intervals."""
    ref, n = d.reference.to_numpy(), len(d)
    idx = np.random.Generator(np.random.PCG64(seed)).integers(0, n, (replicates, n))
    rows = []
    for m, name in METHODS.items():
        b, a = d[f"{m}_before"].to_numpy(), d[f"{m}_after"].to_numpy()
        P0, P1, B0, B1 = _metrics(b, ref), _metrics(a, ref), _metrics(b[idx], ref[idx]), _metrics(a[idx], ref[idx])
        for k in P0:
            q = B1[k] - B0[k]
            ok = np.isfinite(q)
            lo, hi = np.percentile(q[ok], [2.5, 97.5])
            rows.append(dict(method=name, metric=k, before=float(P0[k]), after=float(P1[k]), change=float(P1[k] - P0[k]), ci95_low=lo, ci95_high=hi, replicates=replicates, undefined_replicates=int((~ok).sum())))
    return pd.DataFrame(rows)


def tubule_offset_sensitivity(d, grades, alpha):
    """Estimates after exclusion with unmodified tubule outlines and with outlines moved inwards. No test compares the two."""
    conditions = [f"{m}_{v}" for m in METHODS for v in ("after", "after_offset")]
    g = grade_analysis(d, conditions, grades, alpha)
    t = agreement(d, conditions)[["condition", "n", "mean_signed_difference", "mean_absolute_error", "root_mean_squared_error", "sd_of_differences", "spearman_rho", "spearman_p"]]
    t.insert(2, "fibrosis_mean", [d[k].mean() for k in conditions])
    t.insert(3, "fibrosis_sd", [d[k].std(ddof=1) for k in conditions])
    return t.merge(g[0].drop(columns="n").rename(columns=dict(spearman_rho="rho_grade", spearman_p="p_grade")), on="condition"), g[1]
