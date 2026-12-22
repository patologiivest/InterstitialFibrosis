"""Drawing code of the statistical figures (3, 4 and 5) of the manuscript.

The layout (positions in pixels of the published files, origin top left) is that of the manuscript. Axis limits are the published ones
and are widened only if a value would fall outside. All values come from the two input tables."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Patch, Rectangle
from matplotlib.textpath import TextPath
from scipy.stats import spearmanr, ttest_rel

KEYS = ["sd_before", "sd_after", "rg_before", "rg_after"]
COLOURS = ["deepskyblue", "navy", "lightcoral", "darkred"]
MM = [("Stain deconvolution", "sd_before", "sd_after"), ("Red-minus-green", "rg_before", "rg_after")]


def _reset():
    plt.rcdefaults()
    plt.rcParams["font.family"] = "DejaVu Sans"


def _axes(fig, x0, x1, y0, y1):
    w, h = fig.get_size_inches() * fig.dpi
    return fig.add_axes([x0 / w, 1 - y1 / h, (x1 - x0) / w, (y1 - y0) / h])


def _text(fig, s, x, base, size, bold=False):
    """Text whose ink starts at pixel x, with its baseline at pixel row base."""
    w, h = fig.get_size_inches() * fig.dpi
    weight = "bold" if bold else "normal"
    b = TextPath((0, 0), s, size=size, prop=FontProperties(family="DejaVu Sans", weight=weight)).get_extents().x0 * fig.dpi / 72
    fig.text((x - b) / w, 1 - base / h, s, fontsize=size, fontweight=weight, va="baseline", ha="left")


def _limits(low, high, *values):
    """The published limits, widened by 5 % of the range on a side where a value lies outside."""
    lo, hi = min(np.min(v) for v in values), max(np.max(v) for v in values)
    pad = .05 * (hi - lo)
    return (low if lo >= low else lo - pad), (high if hi <= high else hi + pad)


def _save(fig, out, dpi, **k):
    """PNG, PDF and SVG."""
    with plt.rc_context({"pdf.fonttype": 42, "svg.fonttype": "path", "svg.hashsalt": "InterstitialFibrosis"}):
        fig.savefig(out.with_suffix(".png"), dpi=dpi, **k)
        fig.savefig(out.with_suffix(".pdf"), metadata={"CreationDate": None}, **k)
        fig.savefig(out.with_suffix(".svg"), metadata={"Date": None}, **k)
    plt.close(fig)


def _sci(p):
    m, e = f"{p:.2e}".split("e")
    return m, int(e)


def _sci_unicode(p):
    m, e = _sci(p)
    return f"{m} × 10" + str(e).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))


def _sci_math(p):
    m, e = _sci(p)
    return rf"${m} \times 10^{{{e}}}$"


def figure3(d, grades, out, dpi=None):
    """Fibrosis per biopsy (a) and by pathology grade (b). d must be sorted by grade."""
    _reset()
    W, H, DPI = 6948, 6415, 600
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
    n, D = len(d), [d[k].to_numpy() for k in KEYS]
    p = lambda i, j: _sci_unicode(ttest_rel(D[i], D[j]).pvalue)

    ax = _axes(fig, 379.5, 6889.5, 204.5, 2686.5)
    long = d.assign(number=np.arange(1, n + 1)).melt(id_vars="number", value_vars=KEYS)
    sns.barplot(data=long, x="number", y="value", hue="variable", hue_order=KEYS, palette=COLOURS, ax=ax, legend=False)
    ax.set_xlim(-1.3, n + .3)
    ax.set_ylim(0, 1.05 * max(x.max() for x in D))
    ax.set_yticks(range(0, int(ax.get_ylim()[1]) + 1, 5))
    ax.set_title("Fibrosis per case: Stain deconvolution vs Red-minus-green (before and after structure removal)", fontsize=15)
    ax.set_xlabel("")
    ax.set_ylabel("Fibrosis (%)", fontsize=15)
    ax.grid(axis="y", alpha=0.3)

    def box(x, base, colour):
        fig.add_artist(Rectangle((x / W, 1 - (base - 14) / H), 125 / W, 83 / H, transform=fig.transFigure, fc=colour, ec="none"))

    for base, label, x, pairs in ((347, "Between methods:", 517, ((0, 2), (1, 3))), (472, "Within methods:", 513, ((0, 1), (2, 3)))):
        _text(fig, label, x, base, 12)
        for (i, j), (r1, a, r2, t), end in zip(pairs, ((1677, 1856, 2106, 2289), (3708, 3886, 4138, 4322)), (",", "")):
            box(r1, base, COLOURS[i])
            _text(fig, "and", a, base, 12)
            box(r2, base, COLOURS[j])
            _text(fig, f"p-value = {p(i, j)}{end}", t, base, 12)
    unit = round(6510 / (n + 1.6))
    first = round(379.5 + 1.3 * 6510 / (n + 1.6))
    start = 0
    for g in grades:
        k = int((d.grade == g).sum())
        l, r = ((first + unit * v) / W for v in (start - .5, start + k - .5))
        start += k
        y = [1 - v / H for v in (2879, 2985, 2985, 2879)]
        fig.add_artist(plt.Line2D([l, l, r, r], y, color="k", lw=1.5, solid_capstyle="butt"))
        fig.text((l + r) / 2, 1 - 3135 / H, g, fontsize=12, ha="center", va="baseline")

    bx = _axes(fig, 379.5, 6889.5, 3555.5, 6036.5)
    long = d.melt(id_vars="grade", value_vars=KEYS)
    sns.boxplot(data=long, x="grade", y="value", hue="variable", order=grades, hue_order=KEYS, palette=COLOURS, width=.6, linecolor="grey", linewidth=1,
                medianprops=dict(color="black", linewidth=1.2), ax=bx, legend=False)
    lo, hi = min(x.min() for x in D), max(x.max() for x in D)
    bx.set_ylim(lo - .05 * (hi - lo), hi + .05 * (hi - lo))
    bx.set_yticks(range(5 * int(-(-bx.get_ylim()[0] // 5)), int(hi) + 1, 5))
    bx.grid(True)
    bx.set_axisbelow(True)
    bx.set_xlabel("Pathology Grading", fontsize=15)
    bx.set_ylabel("Fibrosis (%)", fontsize=15)
    bx.tick_params(axis="x", labelsize=13)
    names = ["Before, Stain deconvolution", "After, Stain deconvolution", "Before, Red-minus-green", "After, Red-minus-green"]
    rho = [spearmanr(d[k], d.grade_code) for k in KEYS]
    handles = [Patch(fc=c, ec="none", label=rf"{t} ($\rho$ = {q[0]:.2f}; p-value = {_sci_unicode(q[1])})") for c, t, q in zip(COLOURS, names, rho)]
    bx.legend(handles=handles, loc="upper left", fontsize=13, handlelength=1.4, labelspacing=0.39, borderaxespad=0,
              bbox_to_anchor=((411 - 379.5) / 6510, 1 - (3587 - 3555.5) / 2481)).set_zorder(10)
    _text(fig, "a", 191, 191, 17, True)
    _text(fig, "b", 197, 3542, 17, True)
    _save(fig, out, dpi or DPI)
    return dict(per_biopsy=ax, by_grade=bx)


def figure4(d, out, dpi=None):
    """Correlation (a, c) and Bland-Altman agreement (b, d; sample SD) with the point-counting reference."""
    _reset()
    W, H, DPI = 12553, 11998, 900
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
    r = d.reference.to_numpy()
    lo, hi = _limits(0, 60, r, d[KEYS])
    means = [(d[k] + r) / 2 for k in KEYS]
    errors = [(d[k] - r).to_numpy() for k in KEYS]
    limits = [e.mean() + s * 1.96 * e.std(ddof=1) for e in errors for s in (-1, 1)]
    panels = {}
    for row, ((name, kb, ka), (t, b), (l1, l2)) in enumerate(zip(MM, ((332, 5174), (6627, 11469)), ("ab", "cd"))):
        cb, ca = COLOURS[2 * row:2 * row + 2]
        ax, bx = _axes(fig, 610, 5808, t, b), _axes(fig, 7265, 12464, t, b)
        ax.grid(True)
        for k, c, w in ((kb, cb, "Before"), (ka, ca, "After")):
            q = spearmanr(d[k], r)
            ax.scatter(r, d[k], s=36, c=c, edgecolors="w", linewidths=.48, label=rf"{w}" + "\n" + rf"($\rho$ = {q[0]:.2f}; p-value = {_sci_math(q[1])})")
        for k, c, w in ((kb, cb, "Before"), (ka, ca, "After")):
            m, i = np.polyfit(r, d[k], 1)
            ax.plot([lo, hi], [i + lo * m, i + hi * m], color=c, lw=2.25, label=f"{w}, regression")
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.5)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("Point-counting reference (%)", fontsize=15)
        ax.set_ylabel("Fibrosis (%)", fontsize=15)
        ax.set_title(f"{name} method", fontsize=17)
        ax.legend(loc="lower right", fontsize=12)
        for k, c, w in ((kb, cb, "Before"), (ka, ca, "After")):
            e = (d[k] - r).to_numpy()
            m, s = e.mean(), e.std(ddof=1)
            bx.scatter((d[k] + r) / 2, e, s=36, c=c, alpha=.7)
            bx.axhline(m, color=c, lw=1.5, label=f"{w}, mean difference")
            for j, v in enumerate((m - 1.96 * s, m + 1.96 * s)):
                bx.axhline(v, color=c, lw=1.5, ls="--", alpha=.6, label=f"{w}, ±1.96 SD" if j == 0 else None)
        bx.set_xlim(*_limits(8, 44, *means))
        bx.set_ylim(*_limits(-9, 22.04, *errors, limits))
        bx.set_xlabel("Mean of computational and reference estimates (%)", fontsize=15)
        bx.set_ylabel("Computational estimate − reference (pp)", fontsize=15)
        bx.set_title(f"{name} method", fontsize=17)
        bx.legend(loc="upper left", fontsize=12, labelspacing=.3, borderaxespad=.4)
        _text(fig, l1, 101, t - 68, 18, True)
        _text(fig, l2, 6765 if l2 == "b" else 6755, t - 68, 18, True)
        panels |= {l1: ax, l2: bx}
    _save(fig, out, dpi or DPI)
    return panels


def figure5(d, egfr, out, seed, dpi=None):
    """Fibrosis against creatinine (a, b; all of d) and eGFR (c, d; the rows in egfr). Bands: bootstrapped 95 % intervals of the regression line."""
    _reset()
    sns.set_style("whitegrid")
    plt.rcParams["font.family"] = "DejaVu Sans"
    p_text = lambda p: "<0.001" if p < 0.001 else (f"{p:.3f}" if p < 0.01 else f"{p:.2f}")
    colours = (("#25B7FF", "#0B2E8A"), ("#FF8D8D", "#8B0000"))
    fig, axes = plt.subplots(2, 2, figsize=(21, 11), sharey=True, dpi=100)
    for i, (D, x, label) in enumerate(((d, "creatinine_umol_l", "Serum Creatinine (µmol/L)"), (egfr, "egfr_ckdepi2021", "eGFR (mL/min/1.73m²)"))):
        for j, ((name, kb, ka), (cb, ca)) in enumerate(zip(MM, colours)):
            ax, X = axes[i, j], D[x].to_numpy(float)
            for k, c, w in ((kb, cb, "Before"), (ka, ca, "After")):
                q = spearmanr(X, D[k])
                sns.regplot(x=X, y=D[k].to_numpy(), ax=ax, color=c, ci=95, seed=seed, scatter_kws=dict(s=25, alpha=.85, edgecolor="none"), line_kws=dict(lw=2),
                            label=f"{w} ($\\rho$ = {q[0]:.2f}; p-value = {p_text(q[1])})")
            ax.set_title(f"{name} method" if i == 0 else "", fontsize=24)
            ax.set_xlim(0, X.max() + .05 * (X.max() - X.min()))
            ax.set_ylim(*_limits(0, 60, d[KEYS]))
            ax.set_xlabel(label, fontsize=22)
            ax.set_ylabel("Fibrosis (%)" if j == 0 else "", fontsize=22)
            ax.tick_params(axis="both", labelsize=20)
            ax.legend(loc="upper left" if i == 0 else "upper right", frameon=True, fontsize=12)
            ax.text(-.10, 1.02, "abcd"[2 * i + j], transform=ax.transAxes, fontweight="bold", fontsize=18)
    plt.tight_layout()
    _save(fig, out, dpi or 300, bbox_inches="tight")
    return axes
