"""How much do the reported XGBoost / random forest numbers depend on the random seed? (reporting only, nothing is tuned)"""

import sys

import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

sys.path.insert(0, "model")
from train import GROUPS, FEATURES, TARGET, best_threshold, make_models, make_xgb  # noqa: E402

df = pd.read_csv("data/processed/model_table.csv")
lab = df[df[TARGET].notna() & (df["year"] != 2019)]
tr, va, te = lab[lab.year < 2019], lab[lab.year.between(2020, 2021)], lab[lab.year >= 2022]
trva = pd.concat([tr, va])
y, calm = te[TARGET].astype(int), (te["inflation"] <= 10).values


def run(make, feats, seeds=range(20)):
    out = []
    for s in seeds:
        fit = lambda d: make(s).fit(d[feats], d[TARGET].astype(int))
        pv, pt = fit(tr).predict_proba(va[feats])[:, 1], fit(trva).predict_proba(te[feats])[:, 1]
        t = best_threshold(va[TARGET], pv)
        a = pt >= t
        out.append(
            [
                roc_auc_score(va[TARGET], pv),
                roc_auc_score(y, pt),
                roc_auc_score(y[calm], pt[calm]),
                t,
                precision_score(y, a),
                recall_score(y, a),
                f1_score(y, a),
            ]
        )
    r = pd.DataFrame(out, columns=["val_auc", "test_auc", "test_auc_infl<=10", "threshold", "precision", "recall", "f1"])
    return " | ".join(f"{c} {r[c].mean():.3f} ({r[c].min():.3f}-{r[c].max():.3f})" for c in r)


def forest(s):
    m = make_models()["random_forest"]
    return m.set_params(randomforestclassifier__random_state=s)


xgb = lambda s: make_xgb().set_params(random_state=s)
print("mean (min-max) over 20 seeds\nxgboost      ", run(xgb, FEATURES))
print("random_forest", run(forest, FEATURES))
feats = []
for g, cols in GROUPS.items():
    feats = feats + cols
    print(f"xgb + {g:11}", run(xgb, feats)[:75])
