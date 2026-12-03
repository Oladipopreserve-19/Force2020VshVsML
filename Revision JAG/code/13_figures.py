"""Journal-style figures for the JAG revision. Same data as 10_fair_tests.py and 12_lasso.py; presentation only.
Widths follow Elsevier: single column 90 mm, 1.5 column 140 mm. Output: vector PDF, 600 dpi TIFF and a PNG preview."""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = Path(__file__).resolve().parents[1]; D = R/"data"; F = R/"figures_v2"; F.mkdir(exist_ok=True)
MM = 1/25.4
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8,
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": .6,
    "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600})
OI = dict(black="#000000", orange="#E69F00", sky="#56B4E9", green="#009E73", blue="#0072B2", verm="#D55E00", purple="#CC79A7", grey="#8C8C8C")
def save(fig, name):
    for ext in ("pdf", "tif", "png"):
        kw = {"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tif" else {}
        fig.savefig(F/f"{name}.{ext}", bbox_inches="tight", pad_inches=.02, dpi=600 if ext != "png" else 300, **kw)
    plt.close(fig)

# Figure 1: accuracy against cutoff
cv = pd.read_csv(D/"cutoff_curves.csv", index_col=0); cv = cv[cv.index <= .95]
fig, a = plt.subplots(figsize=(90*MM, 62*MM))
S = [("IGR", "Linear", OI["black"], "-"), ("LAR_O", "Larionov (older)", OI["blue"], "--"), ("CLAV", "Clavier", OI["green"], "-."),
     ("LAR_T", "Larionov (Tertiary)", OI["verm"], ":"), ("ND", "Neutron–density", OI["orange"], (0, (5, 1.5)))]
for m, l, c, z in S:
    a.plot(cv.index, cv[m], color=c, ls=z, lw=1.1, label=l); k = cv[m].idxmax(); a.plot(k, cv[m].max(), "o", ms=3.2, color=c, mec="white", mew=.5, zorder=5)
a.set(xlabel="Shale-volume cutoff", ylabel="Balanced accuracy", xlim=(0, .95), ylim=(.5, .8))
a.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=3, handlelength=2.4, columnspacing=1.0)
save(fig, "Figure_1")

# Figure 2: held-out accuracy, complete-log samples
r = pd.read_csv(D/"results.csv"); r = r[r.subset == "complete"].set_index("method")
r.loc["LASSO_ALL", ["ba", "lo", "hi"]] = [.889, .868, .908]
G = [("Classical cutoffs", [("ND_cv", "Neutron–density cutoff"), ("IGR_cv", "Linear gamma-ray cutoff")], OI["grey"]),
     ("Gamma-ray-only classifiers", [("HGB_IGR", "Boosting, index"), ("HGB_IGR_DEPTH", "Boosting, index + depth"),
        ("HGB_GR_IGR_DEPTH", "Boosting, raw GR + index + depth"), ("HGB_GR", "Boosting, raw GR"), ("HGB_GR_DEPTH", "Boosting, raw GR + depth")], OI["sky"]),
     ("Multi-log classifiers", [("HGB_ALL_IGR", "Boosting, all logs + depth + index"), ("HGB_ALL", "Boosting, all logs + depth"),
        ("HGB_ALL_nodepth", "Boosting, all logs"), ("RF_ALL", "Random forest, all logs + depth"), ("LASSO_ALL", "Lasso, all logs + depth")], OI["blue"])]
rows, y, ys, labs, cols, heads = [], 0, [], [], [], []
for g, items, c in G[::-1]:
    for m, l in items[::-1]: ys.append(y); labs.append(l); cols.append(OI["verm"] if m == "LASSO_ALL" else c); rows.append(m); y += 1
    heads.append((y-.15, g)); y += 1.1
fig, a = plt.subplots(figsize=(140*MM, 82*MM))
for yy, m, c in zip(ys, rows, cols):
    a.plot([r.loc[m, "lo"], r.loc[m, "hi"]], [yy, yy], color=c, lw=1.3, solid_capstyle="butt"); a.plot(r.loc[m, "ba"], yy, "o", color=c, ms=4, mec="white", mew=.5)
    a.text(.958, yy, f"{r.loc[m, 'ba']:.3f}", va="center", ha="right", fontsize=6.5, color="#333333")
for yy, g in heads: a.text(.705, yy, g, fontsize=7.5, fontweight="bold", va="bottom", bbox=dict(fc="white", ec="none", pad=.5), zorder=4)
for yy, _ in heads[:-1]: a.axhline(yy+.75, color="#D9D9D9", lw=.5)
a.axvline(r.loc["IGR_cv", "ba"], color=OI["grey"], ls=(0, (3, 2)), lw=.7, zorder=0)
a.set_yticks(ys, labs); a.tick_params(axis="y", length=0); a.spines["left"].set_visible(False)
a.set(xlim=(.705, .96), ylim=(-.8, y-.4), xlabel="Balanced accuracy on held-out wells (complete-log samples)")
save(fig, "Figure_2")

# Figure 3: per-well comparison
pw = pd.read_csv(D/"per_well.csv").dropna(subset=["HGB_ALL", "IGR_cv"]); win = pw.HGB_ALL > pw.IGR_cv
fig, a = plt.subplots(figsize=(90*MM, 86*MM))
a.plot([.3, 1], [.3, 1], color="#555555", lw=.7, ls=(0, (3, 2)), zorder=0)
a.scatter(pw.IGR_cv[win], pw.HGB_ALL[win], s=11, color=OI["blue"], edgecolor="white", lw=.3, label=f"Boosting better ({win.sum()} wells)")
a.scatter(pw.IGR_cv[~win], pw.HGB_ALL[~win], s=11, color=OI["verm"], edgecolor="white", lw=.3, label=f"Cutoff better ({(~win).sum()} wells)")
a.set(xlim=(.3, 1.01), ylim=(.3, 1.01), aspect="equal", xlabel="Gamma-ray cutoff, balanced accuracy", ylabel="Gradient boosting (all logs), balanced accuracy")
a.set_xticks(np.arange(.3, 1.01, .1)); a.set_yticks(np.arange(.3, 1.01, .1))
a.legend(frameon=False, loc="lower right", handletextpad=.3)
save(fig, "Figure_3")

# Figure 4: gain by stratigraphic group
b = pd.read_csv(D/"by_group.csv"); b["name"] = b.group.str.replace(" Gp.", "", regex=False).str.replace("Baat", "Båt")
b = b.iloc[::-1].reset_index(drop=True); sig = (b.lo > 0) | (b.hi < 0)
fig, a = plt.subplots(figsize=(140*MM, 70*MM))
a.axvline(0, color="#555555", lw=.7, ls=(0, (3, 2)), zorder=0)
for i, rw in b.iterrows():
    c = OI["blue"] if sig[i] else OI["grey"]
    a.plot([rw.lo, rw.hi], [i, i], color=c, lw=1.3, solid_capstyle="butt")
    a.plot(rw.gain, i, "o", ms=4.2, color=c if sig[i] else "white", mec=c, mew=1)
a.set_yticks(range(len(b)), [f"{n}  ({w})" for n, w in zip(b.name, b.wells)]); a.tick_params(axis="y", length=0); a.spines["left"].set_visible(False)
a.set(xlabel="Gain in balanced accuracy, gradient boosting minus gamma-ray cutoff", ylim=(-.6, len(b)-.4))
a.text(1.0, 1.0, "Filled: 95% interval excludes zero", transform=a.transAxes, ha="right", va="bottom", fontsize=6.5, color="#333333")
save(fig, "Figure_4")
print("DONE", sorted(p.name for p in F.iterdir()))
