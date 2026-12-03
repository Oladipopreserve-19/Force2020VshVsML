"""Lasso (L1 logistic regression) baseline on the same well-held-out folds as 10_fair_tests.py.
Inputs: the same logs as HGB_ALL. Missing values: median of the training wells plus a missing flag per log.
Logs standardised on training wells. Penalty C chosen by inner 3-fold GroupKFold on training wells only."""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as BA
R = Path(__file__).resolve().parents[1]; O = R/"data"
P = pd.read_pickle(O/"predictions.pkl")
raw = pd.read_pickle(R.parent/"data"/"force_all_wells.pkl").loc[P.index]
raw["NPHI"] = np.where(raw.NPHI > 1.5, raw.NPHI/100, raw.NPHI); raw["LRD"] = np.log10(raw.RDEP.clip(lower=.01))
A = ["GR", "RHOB", "NPHI", "DTC", "PEF", "CALI", "LRD", "DEPTH_MD"]
X0 = raw[A].astype(float); y = P.y.values; W, wells = pd.factorize(P.WELL); n = len(wells)
folds = list(GroupKFold(5).split(X0, y, P.WELL)); CS = [1e-4, 1e-3, 1e-2, 1e-1, 1]
def prep(tr, te_idx):
    med = X0.iloc[tr].median(); a = X0.fillna(med); mu, sd = a.iloc[tr].mean(), a.iloc[tr].std()
    Z = (a-mu)/sd; F = X0.isna().astype(float).add_suffix("_miss"); M = pd.concat([Z, F], axis=1)
    return M.iloc[tr].values, M.iloc[te_idx].values, list(M.columns)
def fit(Xt, yt, C): return LogisticRegression(l1_ratio=1, solver="saga", C=C, class_weight="balanced", max_iter=200, tol=1e-3).fit(Xt, yt)
rng = np.random.default_rng(0); pred = np.full(len(y), np.nan); coefs = []
for k, (tr, te) in enumerate(folds):
    sub = tr[rng.random(len(tr)) < .25]; sc = {}
    for C in CS:
        s = []
        for itr, ite in GroupKFold(3).split(sub, groups=W[sub]):
            a, b, _ = prep(sub[itr], sub[ite]); s.append(BA(y[sub[ite]], fit(a, y[sub[itr]], C).predict(b)))
        sc[C] = np.mean(s)
    Cb = max(sc, key=sc.get); a, b, cols = prep(tr, te); m = fit(a, y[tr], Cb); pred[te] = m.predict(b)
    coefs.append(pd.Series(m.coef_[0], cols, name=f"fold{k+1}_C{Cb}")); print("fold", k+1, "C", Cb, {c: round(v, 4) for c, v in sc.items()}, flush=True)
P["LASSO_ALL"] = pred
def counts(p, ok):
    b = lambda m: np.bincount(W[m], minlength=n)
    return np.c_[b(ok&(y==1)&(p==1)), b(ok&(y==1)), b(ok&(y==0)&(p==0)), b(ok&(y==0))]
ba = lambda c: .5*(c[0]/c[1]+c[2]/c[3]); one = np.ones(len(y), bool)
B = np.random.default_rng(1).multinomial(n, [1/n]*n, size=2000)
def boot(C): s = B @ C; return .5*(s[:, 0]/s[:, 1]+s[:, 2]/s[:, 3])
st = {m: counts(P[m].values, one) for m in ["LASSO_ALL", "HGB_ALL", "IGR_cv"]}
out = ["LASSO_ALL balanced accuracy %.4f  95%% CI %.4f to %.4f" % (ba(st["LASSO_ALL"].sum(0)), *np.percentile(boot(st["LASSO_ALL"]), [2.5, 97.5]))]
for a_, b_ in [("LASSO_ALL", "IGR_cv"), ("HGB_ALL", "LASSO_ALL"), ("HGB_ALL", "IGR_cv")]:
    q = np.percentile(boot(st[a_])-boot(st[b_]), [2.5, 97.5]); out.append(f"{a_} - {b_}: {ba(st[a_].sum(0))-ba(st[b_].sum(0)):+.4f} (95% {q[0]:+.4f} to {q[1]:+.4f})")
def pw(C): C = C.astype(float); g = (C[:, 1] > 0)&(C[:, 3] > 0)&(C[:, [1, 3]].sum(1) > 100); return np.where(g, .5*(C[:, 0]/np.maximum(C[:, 1], 1)+C[:, 2]/np.maximum(C[:, 3], 1)), np.nan)
L, H, I = pw(st["LASSO_ALL"]), pw(st["HGB_ALL"]), pw(st["IGR_cv"]); ok = ~np.isnan(L)&~np.isnan(I)
out += [f"Lasso beats cutoff in {int((L[ok] > I[ok]).sum())} of {int(ok.sum())} wells", f"HGB beats Lasso in {int((H[ok] > L[ok]).sum())} of {int(ok.sum())} wells"]
cf = pd.concat(coefs, axis=1); cf["mean"] = cf.mean(1); cf.round(4).to_csv(O/"lasso_coefficients.csv")
P[["LASSO_ALL"]].to_pickle(O/"lasso_predictions.pkl"); (O/"lasso_results.txt").write_text("\n".join(out)); print("\n".join(out)); print(cf.round(3)); print("DONE")
