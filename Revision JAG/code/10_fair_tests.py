"""Fair comparison of cutoffs and classifiers on FORCE 2020 (revision).
Endpoints: P5/P95 of every valid sample in the well, labelled or not. Cutoffs: chosen on training wells only.
Gamma-ray classifiers: raw GR and the same per-well normalised index used by the cutoff. CIs: 2000 bootstrap draws of wells."""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier as H
R = Path(__file__).resolve().parents[1]; S = R.parent/"data"; O = R/"data"
raw = pd.read_pickle(S/"force_all_wells.pkl"); old = pd.read_pickle(S/"vsh_classical.pkl"); op = pd.read_pickle(S/"predictions.pkl")
raw["NP"] = np.where(raw.NPHI > 1.5, raw.NPHI/100, raw.NPHI); raw["SEP"] = raw.NP - (2.65-raw.RHOB)/1.65
def scale(c):
    g = raw.groupby("WELL")[c]; lo, hi = g.transform(lambda s: s.quantile(.05)), g.transform(lambda s: s.quantile(.95))
    return ((raw[c]-lo)/(hi-lo)).clip(0, 1)
raw["IGR"], raw["ND"] = scale("GR"), scale("SEP")
d = raw.loc[op.index].copy(); d["LITH"] = old.LITH.loc[op.index]; d["y"] = (d.LITH == "Shale").astype(int); assert (d.y == op.y).all()
d["LRD"] = np.log10(d.RDEP.clip(lower=.01)); d["NPHI"] = d.NP
d["IGR_old"], d["ND_old"] = old.VSH_LINEAR.loc[d.index], old.VSH_ND.loc[d.index]
raw_mixed = raw.loc[old.index[old.LITH == "Sand/Shale"], ["IGR", "ND"]].median()
i = d.IGR; d["LAR_T"] = .083*(2**(3.7*i)-1); d["LAR_O"] = .33*(2**(2*i)-1); d["CLAV"] = 1.7-np.sqrt(np.clip(3.38-(i+.7)**2, 0, None))
W, wells = pd.factorize(d.WELL); n = len(wells); y = d.y.values
def counts(p, ok):  # per-well: shale right, shale n, sand right, sand n
    b = lambda m: np.bincount(W[m], minlength=n)
    return np.c_[b(ok&(y==1)&(p==1)), b(ok&(y==1)), b(ok&(y==0)&(p==0)), b(ok&(y==0))]
ba = lambda c: .5*(c[0]/c[1]+c[2]/c[3])
def f1sand(c): return 2*c[2]/(2*c[2]+(c[3]-c[2])+(c[1]-c[0]))
GRID = np.round(np.arange(.01, .991, .01), 2); folds = list(GroupKFold(5).split(d, d.y, d.WELL))
P = pd.DataFrame(index=d.index); cut = []; curve = {}
for m in ["IGR", "LAR_T", "LAR_O", "CLAV", "ND", "IGR_old", "ND_old"]:
    v = d[m].values; ok = ~np.isnan(v); C = np.array([counts((v > c).astype(int), ok) for c in GRID]); curve[m] = [ba(C[j].sum(0)) for j in range(len(GRID))]
    p = np.full(len(d), np.nan)
    for k, (tr, te) in enumerate(folds):
        w = np.unique(W[tr]); c = GRID[int(np.argmax([ba(C[j][w].sum(0)) for j in range(len(GRID))]))]; cut.append((m, k+1, c)); p[te] = np.where(ok[te], v[te] > c, np.nan)
    P[m+"_cv"] = p
    for c in (.35, .4, .5): P[f"{m}_{c}"] = np.where(ok, v > c, np.nan)
pd.DataFrame(cut, columns=["method", "fold", "cutoff"]).to_csv(O/"cutoffs.csv", index=False); pd.DataFrame(curve, index=GRID).to_csv(O/"cutoff_curves.csv")
A = ["GR", "RHOB", "NPHI", "DTC", "PEF", "CALI", "LRD", "DEPTH_MD"]
M = dict(HGB_ALL=A, HGB_ALL_nodepth=A[:-1], HGB_ALL_IGR=A+["IGR"], HGB_GR_DEPTH=["GR", "DEPTH_MD"], HGB_GR=["GR"], HGB_IGR=["IGR"], HGB_IGR_DEPTH=["IGR", "DEPTH_MD"], HGB_GR_IGR_DEPTH=["GR", "IGR", "DEPTH_MD"])
for nm, f in M.items():
    P[nm] = np.nan
    for tr, te in folds:
        P.iloc[te, P.columns.get_loc(nm)] = H(max_iter=300, learning_rate=.1, class_weight="balanced", random_state=42).fit(d.iloc[tr][f], y[tr]).predict(d.iloc[te][f])
    print(nm, ba(counts(P[nm].values, np.ones(len(d), bool)).sum(0)).round(4), flush=True)
P["RF_ALL"] = op.RF_ALL.astype(float)
print("HGB_ALL identical to saved:", (P.HGB_ALL == op.HGB_ALL).mean(), " GR_DEPTH:", (P.HGB_GR_DEPTH == op.HGB_GR).mean())
B = np.random.default_rng(1).multinomial(n, [1/n]*n, size=2000); full = d[A].notna().all(axis=1).values
def boot(C): s = B @ C; return .5*(s[:, 0]/s[:, 1]+s[:, 2]/s[:, 3])
rows, st = [], {}
for sub, mask in [("all", np.ones(len(d), bool)), ("complete", full), ("conf1", (d.FORCE_2020_LITHOFACIES_CONFIDENCE == 1).values)]:
    for m in P:
        ok = mask & P[m].notna().values; C = counts(P[m].values, ok); s = C.sum(0); q = np.percentile(boot(C), [2.5, 97.5]); st[sub, m] = C
        rows.append((sub, m, int(ok.sum()), ba(s), *q, f1sand(s)))
pd.DataFrame(rows, columns="subset method n ba lo hi f1_sand".split()).round(4).to_csv(O/"results.csv", index=False)
dr = []
for sub in ("all", "complete"):
    for a, b in [("HGB_ALL", "IGR_cv"), ("HGB_ALL", "ND_cv"), ("HGB_IGR", "IGR_cv"), ("HGB_IGR_DEPTH", "IGR_cv"), ("HGB_GR_DEPTH", "IGR_cv"), ("HGB_GR_IGR_DEPTH", "IGR_cv"), ("IGR_cv", "IGR_0.5"), ("LAR_T_cv", "IGR_cv"), ("LAR_O_cv", "IGR_cv"), ("CLAV_cv", "IGR_cv"), ("ND_cv", "IGR_cv"), ("HGB_ALL_nodepth", "HGB_ALL")]:
        if (st[sub, a][:, [1, 3]].sum() != st[sub, b][:, [1, 3]].sum()):   # different samples: restrict to common
            ok = P[a].notna().values & P[b].notna().values & (full if sub == "complete" else True); x, z = counts(P[a].values, ok), counts(P[b].values, ok)
        else: x, z = st[sub, a], st[sub, b]
        q = np.percentile(boot(x)-boot(z), [2.5, 97.5]); dr.append((sub, a, b, int(x[:, [1, 3]].sum()), ba(x.sum(0))-ba(z.sum(0)), *q))
pd.DataFrame(dr, columns="subset a b n diff lo hi".split()).round(4).to_csv(O/"differences.csv", index=False)
pw = pd.DataFrame({"WELL": wells, "n": np.bincount(W), "shale_frac": np.bincount(W, y)/np.bincount(W)})
for m in ["HGB_ALL", "IGR_cv", "IGR_0.5", "ND_cv", "HGB_IGR_DEPTH"]:
    C = st["all", m].astype(float); g = (C[:, 1] > 0)&(C[:, 3] > 0)&(C[:, [1, 3]].sum(1) > 100); pw[m] = np.where(g, .5*(C[:, 0]/np.where(C[:, 1] > 0, C[:, 1], 1)+C[:, 2]/np.where(C[:, 3] > 0, C[:, 3], 1)), np.nan)
pw.to_csv(O/"per_well.csv", index=False)
tops = pd.read_excel(S/"lithostrat_groups.xlsx").rename(columns={"Well identifier": "WELL"}); tops["WELL"] = tops.WELL.str.strip(); tops["GROUP"] = tops.Surface.str.replace(" Top", "").str.strip().str.title()
nm = pd.read_csv(S/"well_name_map.csv", index_col=0).npd_well; d["NPD"] = d.WELL.str.strip().map(nm); d["pos"] = np.arange(len(d)); G = np.full(len(d), None, object)
for w, g in d.groupby("NPD"):
    t = tops[tops.WELL == w].sort_values("MD")[["MD", "GROUP"]]
    if len(t): x = pd.merge_asof(g.sort_values("DEPTH_MD")[["DEPTH_MD", "pos"]], t, left_on="DEPTH_MD", right_on="MD"); G[x.pos.values] = x.GROUP.values
gr = []
for g in pd.unique(G):
    if not isinstance(g, str): continue
    mk = G == g
    if mk.sum() < 5000 or len(np.unique(y[mk])) < 2: continue
    x, z = counts(P.HGB_ALL.values, mk), counts(P.IGR_cv.values, mk); nd = counts(P.ND_cv.values, mk & P.ND_cv.notna().values)
    with np.errstate(all="ignore"): df = boot(x)-boot(z)
    q = np.nanpercentile(df, [2.5, 97.5]); gr.append((g, int(mk.sum()), len(np.unique(W[mk])), y[mk].mean(), ba(x.sum(0)), ba(z.sum(0)), ba(nd.sum(0)), ba(x.sum(0))-ba(z.sum(0)), *q))
pd.DataFrame(gr, columns="group n wells shale HGB_ALL IGR_cv ND_cv gain lo hi".split()).sort_values("n", ascending=False).round(3).to_csv(O/"by_group.csv", index=False)
raw_mixed.to_csv(O/"mixed.csv"); P.join(d[["WELL", "DEPTH_MD", "GR", "IGR", "ND", "LITH", "y"]]).to_pickle(O/"predictions.pkl")
L = raw.FORCE_2020_LITHOFACIES_LITHOLOGY; print("labelled other lithologies:", int((L.notna()&~L.isin([30000, 65030, 65000])).sum()), "unlabelled:", int(L.isna().sum())); print("changed IGR >0.05:", float(((d.IGR-d.IGR_old).abs() > .05).mean())); print("DONE")
