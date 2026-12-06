"""Why does the gamma-ray cutoff fail? Tests candidate geological causes of
misclassification by the linear gamma-ray cutoff fitted on training wells.
Inputs: Revision JAG/data/predictions.pkl (held-out predictions), data/force_all_wells.pkl,
NPD group and formation tops. Run from Preprint5_FORCE:
    .venv/bin/python -I Revision_v3/code/15_causes.py
"""
from pathlib import Path
import numpy as np, pandas as pd

P = Path(__file__).resolve().parents[2]; O = P/"Revision_v3/data"; O.mkdir(parents=True, exist_ok=True)
pr = pd.read_pickle(P/"Revision JAG/data/predictions.pkl")
raw = pd.read_pickle(P/"data/force_all_wells.pkl")
cols = ["RHOB", "NPHI", "PEF", "DTC", "RDEP", "CALI"]
d = pr[["WELL", "DEPTH_MD", "GR", "IGR", "LITH", "y", "IGR_cv", "HGB_ALL"]].join(raw[cols])
d["NPHI"] = np.where(d.NPHI > 1.5, d.NPHI/100, d.NPHI)
d["err"] = (d.IGR_cv != d.y).astype(int)
d["type"] = np.select([(d.y == 0) & (d.IGR_cv == 1), (d.y == 1) & (d.IGR_cv == 0)], ["sand_as_shale", "shale_as_sand"], "correct")

# ---- tops: group and formation for every sample
nm = pd.read_csv(P/"data/well_name_map.csv", index_col=0).npd_well
d["NPD"] = d.WELL.str.strip().map(nm); d["pos"] = np.arange(len(d))
def assign(fname, col):
    t = pd.read_excel(P/"data"/fname).rename(columns={"Well identifier": "W"}); t["W"] = t.W.str.strip()
    t[col] = t.Surface.str.replace(" Top", "").str.replace(" Gp.", "").str.replace(" Fm.", "").str.strip().str.title()
    out = np.full(len(d), None, object)
    for w, g in d.groupby("NPD"):
        tt = t[t.W == w].sort_values("MD")[["MD", col]]
        if len(tt): x = pd.merge_asof(g.sort_values("DEPTH_MD")[["DEPTH_MD", "pos"]], tt, left_on="DEPTH_MD", right_on="MD"); out[x.pos.values] = x[col].values
    d[col] = out
assign("lithostrat_groups.xlsx", "GROUP"); assign("lithostrat_formations.xlsx", "FM")

# ---- distance to nearest lithology boundary and to nearest tuff, per well, using all labelled samples
L = raw[["WELL", "DEPTH_MD", "FORCE_2020_LITHOFACIES_LITHOLOGY"]].dropna()
def nearest(a, z):
    k = np.clip(np.searchsorted(a, z), 0, len(a)-1)
    return np.minimum(np.abs(z-a[k]), np.abs(z-a[np.maximum(k-1, 0)]))
bd, td = pd.Series(np.nan, d.index), pd.Series(np.nan, d.index)
for w, g in L.groupby("WELL"):
    g = g.sort_values("DEPTH_MD"); z = g.DEPTH_MD.values; c = g.FORCE_2020_LITHOFACIES_LITHOLOGY.values
    b = (z[1:][c[1:] != c[:-1]] + z[:-1][c[1:] != c[:-1]])/2; tf = z[c == 99000]
    idx = d.index[d.WELL == w]; zz = d.loc[idx, "DEPTH_MD"].values
    if len(b): bd[idx] = nearest(b, zz)
    if len(tf): td[idx] = nearest(tf, zz)
d["d_boundary"], d["d_tuff"] = bd, td

# ---- per-well endpoint stretch: how far the 95th percentile endpoint sits above the well's typical shale
d["hot"] = (d.y == 1) & (d.IGR > 1.0)                         # shale above the 95th percentile endpoint
w = d.groupby("WELL").agg(shale_gr=("GR", lambda s: np.nan), err=("err", "mean"))
sh = d[d.y == 1].groupby("WELL").IGR.median(); w["shale_igr_median"] = sh
sd = d[d.y == 0].groupby("WELL").IGR.median(); w["sand_igr_median"] = sd
w["contrast"] = w.shale_igr_median - w.sand_igr_median
w["sh_err"] = d[d.y == 1].groupby("WELL").err.mean(); w["sa_err"] = d[d.y == 0].groupby("WELL").err.mean()
w.drop(columns="shale_gr").to_csv(O/"per_well_contrast.csv")
print("per-well corr(contrast, error):", round(w[["contrast", "err"]].corr().iloc[0, 1], 3))
print("per-well corr(shale IGR median, shale error):", round(w[["shale_igr_median", "sh_err"]].corr().iloc[0, 1], 3))

# ---- candidate causes, each a flag on a sample
d["near_boundary"] = d.d_boundary < 1.0                         # within 1 m of a lithology change (tool resolution ~0.5-1 m)
d["near_tuff"] = d.d_tuff < 5.0
d["radioactive_sand"] = (d.y == 0) & (d.PEF > 3.5)               # PEF above quartz (1.8) toward feldspar/mica/glauconite
d["low_gr_shale"] = (d.y == 1) & (d.IGR < 0.4) & (d.RHOB > 2.45) # dense shale with sand-like gamma ray
d["organic_shale"] = (d.y == 1) & (d.FM.isin(["Draupne", "Tau", "Mandal", "Farsund", "Kimmeridge Clay", "Heather"]))
d["deep"] = d.DEPTH_MD > 3000

rows = []
for f in ["near_boundary", "near_tuff", "radioactive_sand", "low_gr_shale", "organic_shale", "deep"]:
    m = d[f].fillna(False).astype(bool)
    rows.append([f, int(m.sum()), m.mean(), d.err[m].mean(), d.err[~m].mean(), (d.err & m).sum()/d.err.sum(), d.HGB_ALL[m].eq(d.y[m]).mean()])
r = pd.DataFrame(rows, columns="cause n share_samples err_rate_flag err_rate_other share_of_all_errors hgb_acc_flag".split()).round(3)
r.to_csv(O/"causes.csv", index=False); print(r.to_string())

# ---- error types and depth trend
print(d.type.value_counts(normalize=True).round(3))
d["zbin"] = pd.cut(d.DEPTH_MD, [0, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 6000])
z = d.groupby("zbin", observed=True).apply(lambda g: pd.Series({"n": len(g), "err": g.err.mean(), "sand_igr": g.IGR[g.y == 0].median(), "shale_igr": g.IGR[g.y == 1].median(), "sand_rhob": g.RHOB[g.y == 0].median(), "shale_rhob": g.RHOB[g.y == 1].median(), "sand_gr": g.GR[g.y == 0].median(), "shale_gr": g.GR[g.y == 1].median()}))
z.round(3).to_csv(O/"depth_trend.csv"); print(z.round(3).to_string())

# ---- formation-level breakdown of errors
f = d.dropna(subset=["FM"]).groupby("FM").agg(n=("err", "size"), err=("err", "mean"), sand_as_shale=("type", lambda s: (s == "sand_as_shale").mean()), shale_as_sand=("type", lambda s: (s == "shale_as_sand").mean()), pef_sand=("PEF", "median"), hgb=("HGB_ALL", lambda s: np.nan))
f["hgb"] = d.dropna(subset=["FM"]).assign(ok=lambda x: x.HGB_ALL == x.y).groupby("FM").ok.mean()
f = f[f.n >= 5000].sort_values("err", ascending=False).round(3); f.to_csv(O/"by_formation.csv"); print(f.head(20).to_string())
d.drop(columns=["pos"]).to_pickle(O/"samples_causes.pkl"); print("DONE")
