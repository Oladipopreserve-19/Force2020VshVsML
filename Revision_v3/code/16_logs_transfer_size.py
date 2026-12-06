"""Three practical tests on the same folds and endpoints as Revision JAG/code/10_fair_tests.py.
A. Value of each log: gradient boosting on IGR plus one log at a time, then forward selection.
B. Cutoff transfer: cutoff fitted in one stratigraphic group, applied in another.
C. Training size: how many interpreted wells a multi-log classifier needs to beat the cutoff.
Run from Preprint5_FORCE:  .venv/bin/python -I Revision_v3/code/16_logs_transfer_size.py
"""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier as H
P = Path(__file__).resolve().parents[2]; O = P/"Revision_v3/data"
raw = pd.read_pickle(P/"data/force_all_wells.pkl"); pr = pd.read_pickle(P/"Revision JAG/data/predictions.pkl")
cs = pd.read_pickle(O/"samples_causes.pkl")
d = raw.loc[pr.index].copy(); d["IGR"] = pr.IGR; d["y"] = pr.y; d["GROUP"] = cs.GROUP
d["NPHI"] = np.where(d.NPHI > 1.5, d.NPHI/100, d.NPHI); d["LRD"] = np.log10(d.RDEP.clip(lower=.01))
y = d.y.values; W, wells = pd.factorize(d.WELL); folds = list(GroupKFold(5).split(d, y, d.WELL))
def ba(t, p): t, p = np.asarray(t), np.asarray(p); return .5*(((p == 1) & (t == 1)).sum()/(t == 1).sum()+((p == 0) & (t == 0)).sum()/(t == 0).sum())
hgb = lambda: H(max_iter=300, learning_rate=.1, class_weight="balanced", random_state=42)
def cv(feats, idx_tr_fn=None):
    p = np.zeros(len(d))
    for tr, te in folds:
        tr = idx_tr_fn(tr) if idx_tr_fn else tr
        p[te] = hgb().fit(d.iloc[tr][feats], y[tr]).predict(d.iloc[te][feats])
    return p

import sys
ONLY_C = "--size" in sys.argv
# ---- A. log value
LOGS = {"density": "RHOB", "neutron": "NPHI", "sonic": "DTC", "PEF": "PEF", "resistivity": "LRD", "caliper": "CALI"}
if not ONLY_C:
  rows = [("IGR only", ba(y, cv(["IGR"])))]; print(rows[-1], flush=True)
  for k, v in LOGS.items(): rows.append((f"IGR + {k}", ba(y, cv(["IGR", v])))); print(rows[-1], flush=True)
  sel, left, fwd = ["IGR"], dict(LOGS), []
  while left:
      best = max(((k, ba(y, cv(sel+[v]))) for k, v in left.items()), key=lambda x: x[1])
      sel.append(left.pop(best[0])); fwd.append((" + ".join(["IGR"]+[k for k, v in LOGS.items() if v in sel]), best[0], best[1])); print("fwd", fwd[-1], flush=True)
  pd.DataFrame(rows, columns=["inputs", "balanced_accuracy"]).round(4).to_csv(O/"log_value_single.csv", index=False)
  pd.DataFrame(fwd, columns=["inputs", "added", "balanced_accuracy"]).round(4).to_csv(O/"log_value_forward.csv", index=False)

  # ---- B. cutoff transfer between groups (fit on training wells of group a, score on held-out wells of group b)
  GRID = np.round(np.arange(.01, .991, .01), 2); G = ["Nordland Gp.", "Hordaland Gp.", "Rogaland Gp.", "Shetland Gp.", "Cromer Knoll Gp.", "Viking Gp.", "Dunlin Gp.", "Vestland Gp.", "Baat Gp.", "Hegre Gp."]
  i, g = d.IGR.values, d.GROUP.values; T = np.zeros((len(G), len(G))); bestc = {}
  for a_, a in enumerate(G):
      pp = {b: [] for b in G}; cs_ = []
      for tr, te in folds:
          m = tr[g[tr] == a]; c = GRID[np.argmax([ba(y[m], i[m] > c) for c in GRID])]; cs_.append(c)
          for b in G: mt = te[g[te] == b]; pp[b].append((y[mt], (i[mt] > c).astype(int)))
      bestc[a] = np.mean(cs_)
      for b_, b in enumerate(G): T[a_, b_] = ba(np.concatenate([u for u, _ in pp[b]]), np.concatenate([v for _, v in pp[b]]))
  T = pd.DataFrame(T, index=[x.replace(" Gp.", "") for x in G], columns=[x.replace(" Gp.", "") for x in G]).round(3)
  T["fitted_cutoff"] = [round(bestc[a], 2) for a in G]; T.to_csv(O/"cutoff_transfer.csv"); print(T.to_string(), flush=True)

GRID = np.round(np.arange(.01, .991, .01), 2); i = d.IGR.values
# ---- C. training size: k training wells drawn from each training fold, 3 repeats
A = ["GR", "RHOB", "NPHI", "DTC", "PEF", "CALI", "LRD", "DEPTH_MD"]; rng = np.random.default_rng(7); res = []
for k in [2, 5, 10, 20, 40, 94]:
    for r in range(3 if k < 94 else 1):
        pa, pc = np.zeros(len(d)), np.zeros(len(d))
        for tr, te in folds:
            tw = np.unique(W[tr]); pick = rng.choice(tw, size=min(k, len(tw)), replace=False); m = tr[np.isin(W[tr], pick)]
            AA = [c for c in A if d.iloc[m][c].notna().any()]; pa[te] = hgb().fit(d.iloc[m][AA], y[m]).predict(d.iloc[te][AA])
            c = GRID[np.argmax([ba(y[m], i[m] > c) for c in GRID])]; pc[te] = i[te] > c
        res.append((k, r, ba(y, pa), ba(y, pc))); print("size", res[-1], flush=True)
pd.DataFrame(res, columns=["train_wells_per_fold", "repeat", "hgb_all", "gr_cutoff"]).round(4).to_csv(O/"training_size.csv", index=False)
print("DONE")
