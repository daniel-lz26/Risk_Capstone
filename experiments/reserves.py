"""
Experiment: do foreign reserves, external debt and import cover improve the model?

Decision rule (fixed before running): keep the data only if mean ROC-AUC improves on BOTH
  - validation: train 2011-2018, score 2020-2021
  - walk-forward: each year 2014-2018 scored by a model trained only on earlier years
The 2022-2024 test years are never read here.

Usage (from repo root): python experiments/reserves.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, "model")
from train import FEATURES, TARGET, make_xgb  # noqa: E402

RAW = Path("data/raw/metricshour/metricshour_global_economic_indicators.csv")
SEEDS = range(20)
SERIES = ["foreign_reserves_usd", "imports_usd", "external_debt_usd", "gdp_usd"]
SETS = {
    "current model": [],
    "+ import cover": ["import_cover_months"],
    "+ all reserves/debt": ["import_cover_months", "reserves_pct_gdp", "reserves_change", "ext_debt_pct_gdp"],
}


def new_features() -> pd.DataFrame:
    raw = pd.read_csv(RAW, keep_default_na=False, na_values=[""], low_memory=False)
    raw = raw[raw["indicator"].isin(SERIES) & (raw["period_type"] == "annual") & raw["year"].between(2009, 2025)]
    w = raw.pivot(index=["country_code3", "year"], columns="indicator", values="value")
    full = pd.MultiIndex.from_product([w.index.levels[0], range(2009, 2026)], names=["iso3", "year"])
    w = w.reindex(full)  # no gaps, so shift(1) is always exactly one year
    g = w.groupby("iso3")
    out = pd.DataFrame(
        {
            "import_cover_months": w["foreign_reserves_usd"] / (w["imports_usd"] / 12),
            "reserves_pct_gdp": w["foreign_reserves_usd"] / w["gdp_usd"] * 100,
            "reserves_change": (w["foreign_reserves_usd"] / g["foreign_reserves_usd"].shift(1) - 1) * 100,
        }
    )
    # external debt is published late -> previous year's value
    out["ext_debt_pct_gdp"] = (w["external_debt_usd"] / w["gdp_usd"] * 100).groupby("iso3").shift(1)
    return out.replace([np.inf, -np.inf], np.nan).reset_index()


def main() -> None:
    df = pd.read_csv("data/processed/model_table.csv").merge(new_features(), on=["iso3", "year"], how="left", validate="1:1")
    cols = SETS["+ all reserves/debt"]
    print("Share of rows with data:\n", df.groupby("year")[cols].apply(lambda g: g.notna().mean()).round(2).loc[[2011, 2015, 2018, 2021, 2025]].to_string())
    print("\nSri Lanka:\n", df[(df.iso3 == "LKA") & df.year.between(2017, 2021)][["year", *cols]].round(1).to_string(index=False))

    lab = df[df[TARGET].notna() & (df["year"] != 2019) & (df["year"] <= 2021)]
    folds = {
        "walk-forward 2014-18": [(lab[lab.year < y], lab[lab.year == y]) for y in range(2014, 2019)],
        "validation 2020-21": [(lab[lab.year < 2019], lab[lab.year >= 2020])],
    }
    rows, per_seed = [], {}
    for name, extra in SETS.items():
        feats = FEATURES + extra
        for fold, pairs in folds.items():
            for subset in ["all", "inflation <= 10"]:
                per_seed[name, fold, subset] = []
        for seed in SEEDS:
            for fold, pairs in folds.items():
                res = {"all": [], "inflation <= 10": []}
                for tr, te in pairs:
                    p = make_xgb().set_params(random_state=seed).fit(tr[feats], tr[TARGET].astype(int)).predict_proba(te[feats])[:, 1]
                    calm = (te["inflation"] <= 10).values
                    for k, m in {"all": np.ones(len(te), bool), "inflation <= 10": calm}.items():
                        res[k].append((roc_auc_score(te[TARGET][m], p[m]), average_precision_score(te[TARGET][m], p[m])))
                for k, v in res.items():
                    per_seed[name, fold, k].append(np.mean(v, axis=0))
    for (name, fold, subset), v in per_seed.items():
        v, base = np.array(v), np.array(per_seed["current model", fold, subset])
        rows.append(
            {
                "fold": fold,
                "rows": subset,
                "data": name,
                "roc_auc": v[:, 0].mean(),
                "pr_auc": v[:, 1].mean(),
                "auc_gain": (v - base)[:, 0].mean(),
                "seeds_better": f"{int(((v - base)[:, 0] > 0).sum())}/{len(v)}",
            }
        )
    print("\n", pd.DataFrame(rows).sort_values(["fold", "rows"], kind="stable").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
