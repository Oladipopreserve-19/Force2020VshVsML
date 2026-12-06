"""Journal-style Figures 5-9 for the v3 manuscript, matching Figures 1-4 (Revision JAG/code/13_figures.py):
Arial 7-8 pt, Okabe-Ito colours, Elsevier widths (90 mm single, 140 mm 1.5, 190 mm double column),
vector PDF, 600 dpi TIFF and a 300 dpi PNG preview. Run from Preprint5_FORCE:
    .venv/bin/python -I Revision_v3/code/17_figures.py
"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
P = Path(__file__).resolve().parents[2]; O = P/"Revision_v3/data"; F = P/"Revision_v3/figures"; F.mkdir(exist_ok=True)
MM = 1/25.4
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8,
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": .6,
    "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600})
SAND, SHALE, GREY, BLUE, VERM = "#E69F00", "#0072B2", "#8C8C8C", "#0072B2", "#D55E00"
def save(fig, name):
    for ext in ("pdf", "tif", "png"):
        kw = {"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tif" else {}
        fig.savefig(F/f"{name}.{ext}", bbox_inches="tight", pad_inches=.02, dpi=600 if ext != "png" else 300, **kw)
    plt.close(fig)
def tag(a, t): a.text(-.02, 1.04, t, transform=a.transAxes, fontweight="bold", fontsize=9, ha="right", va="bottom")
def grid(a, axis="x"): a.grid(axis=axis, color="#E5E5E5", lw=.5); a.set_axisbelow(True)
d = pd.read_pickle(O/"samples_causes.pkl")

# ---- Figure 5: depth trends
z = pd.read_csv(O/"depth_trend.csv"); mid = np.array([500, 1250, 1750, 2250, 2750, 3250, 3750, 4500])
fig, ax = plt.subplots(1, 3, figsize=(190*MM, 75*MM), sharey=True, gridspec_kw={"wspace": .12})
for a, (sc, shc, xl) in zip(ax[:2], [("sand_gr", "shale_gr", "Median gamma ray (API)"), ("sand_rhob", "shale_rhob", "Median bulk density (g cm$^{-3}$)")]):
    a.plot(z[sc], mid, "o-", color=SAND, ms=4, lw=1.2); a.plot(z[shc], mid, "s-", color=SHALE, ms=4, lw=1.2); a.set_xlabel(xl); grid(a)
ax[0].text(z.sand_gr.iloc[0]+2, 380, "Sandstone", color=SAND, fontsize=7, va="bottom"); ax[0].text(z.shale_gr.iloc[-1]-2, 4650, "Shale", color=SHALE, fontsize=7, ha="right", va="top")
ax[2].fill_betweenx(mid, 0, z.err, color="#E5E5E5"); ax[2].plot(z.err, mid, "k^-", ms=4, lw=1.2); ax[2].set_xlim(0, .35); ax[2].set_xlabel("Gamma-ray cutoff error rate"); grid(ax[2])
ax[0].set_ylabel("Measured depth (m)"); ax[0].set_ylim(4800, 200)
for a, t in zip(ax, "abc"): tag(a, t)
save(fig, "Figure_5")

# ---- Figure 6: errors by formation
f = pd.read_csv(O/"by_formation.csv").head(16).iloc[::-1].reset_index(drop=True)
fig, a = plt.subplots(figsize=(140*MM, 95*MM)); yy = np.arange(len(f))
a.barh(yy, f.shale_as_sand, color=SHALE, height=.7, label="Shale classified as sand")
a.barh(yy, f.sand_as_shale, left=f.shale_as_sand, color=SAND, height=.7, label="Sand classified as shale")
for k, r in f.iterrows(): a.text(r.err+.008, k, f"{r.err:.2f}", va="center", fontsize=6.5, color="#333333")
a.set_yticks(yy, [x.replace("Roedby", "Rødby").replace("Vaale", "Våle").replace("Aasgard", "Åsgard") for x in f.FM])
a.set_xlim(0, .72); a.set_xlabel("Fraction of samples misclassified by the gamma-ray cutoff"); grid(a)
a.legend(frameon=False, loc="lower right"); save(fig, "Figure_6")

# ---- Figure 7: PEF and per-well shale index
s = d[d.y == 1].copy(); edges = [0, 2.5, 3, 3.5, 4, 4.5, 5, 6, 10]; s["b"] = pd.cut(s.PEF, edges)
e = s.groupby("b", observed=True).agg(err=("err", "mean"), n=("err", "size")); xm = [1.9, 2.75, 3.25, 3.75, 4.25, 4.75, 5.5, 7.0]
w = pd.read_csv(O/"per_well_contrast.csv").dropna(subset=["shale_igr_median", "sh_err"])
fig, ax = plt.subplots(1, 2, figsize=(190*MM, 72*MM), gridspec_kw={"wspace": .3})
a = ax[0]; a.plot(xm, e.err, "o-", color=SHALE, ms=4, lw=1.2); a.axvline(5.08, color=GREY, ls=":", lw=.8); a.text(5.15, .05, "calcite\n5.08", color=GREY, fontsize=6.5)
a.axvline(1.81, color=GREY, ls=":", lw=.8); a.text(1.88, .25, "quartz\n1.81", color=GREY, fontsize=6.5)
a.set(xlabel="Photoelectric factor of shale (b e$^{-1}$)", ylabel="Fraction of shale classified as sand", ylim=(0, .32), xlim=(1.5, 7.5)); grid(a, "y"); tag(a, "a")
a = ax[1]; a.scatter(w.shale_igr_median, w.sh_err, s=9, color=SHALE, alpha=.75, edgecolor="none")
k = np.polyfit(w.shale_igr_median, w.sh_err, 1); xx = np.linspace(w.shale_igr_median.min(), w.shale_igr_median.max(), 50); a.plot(xx, np.polyval(k, xx), color="k", lw=.8)
r = np.corrcoef(w.shale_igr_median, w.sh_err)[0, 1]; a.text(.97, .95, f"r = {r:.2f}".replace("-", "−")+f"\n{len(w)} wells", transform=a.transAxes, ha="right", va="top", fontsize=7)
a.set(xlabel="Median gamma-ray index of shale in well", ylabel="Shale error rate in well", ylim=(-.02, None)); grid(a, "both"); tag(a, "b")
save(fig, "Figure_7")

# ---- Figure 8: log value and training size
lv = pd.read_csv(O/"log_value_forward.csv"); base = pd.read_csv(O/"log_value_single.csv").iloc[0, 1]
ts = pd.read_csv(O/"training_size.csv"); tm = ts.groupby("train_wells_per_fold").agg(["mean", "min", "max"])
fig, ax = plt.subplots(1, 2, figsize=(190*MM, 75*MM), gridspec_kw={"wspace": .28})
a = ax[0]; v = [base]+lv.balanced_accuracy.tolist(); x = np.arange(len(v))
a.plot(x, v, "o-", color=BLUE, ms=4, lw=1.2); [a.text(i+(.12 if i < 2 else 0), y+(0 if i < 2 else .004), f"{y:.3f}", ha="left" if i < 2 else "center", va="center" if i < 2 else "bottom", fontsize=6.5) for i, y in zip(x, v)]
a.axhline(.888, color=GREY, ls="--", lw=.8); a.text(len(v)-1, .891, "all logs and depth, 0.888", ha="right", fontsize=6.5, color=GREY)
a.set_xticks(x, ["GR index"]+["+ "+t.replace("PEF", "photoelectric") for t in lv.added], rotation=35, ha="right"); a.set(ylabel="Balanced accuracy, held-out wells", ylim=(.75, .905)); grid(a, "y"); tag(a, "a")
a = ax[1]; k = tm.index.values
a.fill_between(k, tm.hgb_all["min"], tm.hgb_all["max"], color=BLUE, alpha=.15, lw=0); a.plot(k, tm.hgb_all["mean"], "o-", color=BLUE, ms=4, lw=1.2)
a.fill_between(k, tm.gr_cutoff["min"], tm.gr_cutoff["max"], color=VERM, alpha=.15, lw=0); a.plot(k, tm.gr_cutoff["mean"], "s--", color=VERM, ms=4, lw=1.2)
a.text(14, .858, "Gradient boosting,\nall logs", color=BLUE, ha="right", va="bottom", fontsize=7); a.text(94, tm.gr_cutoff["mean"].iloc[-1]-.008, "Gamma-ray cutoff", color=VERM, ha="right", va="top", fontsize=7)
a.set_xscale("log"); a.set_xticks(k, [str(i) for i in k]); a.minorticks_off(); a.set(xlabel="Interpreted training wells", ylabel="Balanced accuracy, held-out wells", ylim=(.68, .905)); grid(a, "y"); tag(a, "b")
save(fig, "Figure_8")

# ---- Figure 9: cutoff transfer
T = pd.read_csv(O/"cutoff_transfer.csv", index_col=0); M = T.drop(columns="fitted_cutoff"); L = (M - np.diag(M.values)[None, :]).clip(upper=0)
nm = [x.replace("Baat", "Båt") for x in L.columns]
cm = LinearSegmentedColormap.from_list("loss", ["#B2182B", "#F4A582", "#FDDBC7", "#FFFFFF"])
fig, a = plt.subplots(figsize=(140*MM, 115*MM)); im = a.imshow(L.values, cmap=cm, vmin=-.16, vmax=0)
for i in range(len(L)):
    for j in range(len(L)):
        v = L.values[i, j]; a.text(j, i, "–" if i == j else f"{v:.2f}".replace("-0.00", "0.00").replace("-", "−"), ha="center", va="center", fontsize=6, color="white" if v < -.1 else "#222222")
a.set_xticks(range(len(L)), nm, rotation=40, ha="right"); a.set_yticks(range(len(L)), [f"{n} ({c:.2f})" for n, c in zip(nm, T.fitted_cutoff)])
a.axhline(3.5, color="k", lw=.8); a.axvline(3.5, color="k", lw=.8); a.spines[:].set_visible(False); a.tick_params(length=0)
a.set_xlabel("Group where the cutoff is applied"); a.set_ylabel("Group where the cutoff is fitted (fitted cutoff)")
cb = fig.colorbar(im, ax=a, fraction=.04, pad=.02); cb.set_label("Change in balanced accuracy\nrelative to the local cutoff"); cb.outline.set_linewidth(.5)
save(fig, "Figure_9")
print("figures done")
