"""
SentinX - train and evaluate the disruption model, explain it with SHAP, write the forecasts.

Input : data/processed/model_table.csv
Output: model/artifacts/{alert_xgboost.joblib, metrics.json, shap_summary.png, shap_values.csv}
        data/processed/predictions.csv

One model, one number:  fragility_score = 100 x P(disruption next year)

Evaluation protocol (years are feature years; the predicted event is one year later):
    train       2011-2018
    excluded    2019   its label is the 2020 COVID shock, which no country-level indicator could foresee
    validation  2020-2021   used to choose the alert threshold
    test        2022-2024   scored once, with models refit on train + validation

Usage (from repo root):
    python model/train.py
"""
import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TABLE_PATH = Path("data/processed/model_table.csv")
PRED_PATH = Path("data/processed/predictions.csv")
ART = Path("model/artifacts")
SEED = 42
TARGET = "disruption_next"
COVID_YEAR = 2019         # feature year whose label is 2020
FIRST_BACKTEST_YEAR = 2014  # walk-forward history starts once there are 3 years to learn from

GROUPS = {
    "economy": ["gdp_growth", "inflation", "trade_pct_gdp", "export_growth", "manuf_pct_gdp", "fdi_pct_gdp",
                "log_gdp_pc", "unemployment", "gdp_growth_vol3", "inflation_vol3",
                "gdp_growth_lag1", "inflation_lag1", "export_growth_lag1", "unemployment_lag1"],
    "finance": ["gov_debt", "current_account"],
    "governance": ["pol_stability", "gov_effectiveness", "rule_of_law"],
    "food": ["food_prod_growth", "undernourishment", "food_import_share"],
    "unrest": ["unrest_per_m", "violent_per_m", "fatalities_per_m",
               "unrest_yoy", "violent_events_yoy", "fatalities_yoy"],
}
FEATURES = [f for group in GROUPS.values() for f in group]


def make_models() -> dict:
    """No class re-weighting: it would inflate the probabilities, and the score IS the probability."""
    impute = lambda: SimpleImputer(strategy="median", keep_empty_features=True)  # medians learned on training rows only
    return {
        # arcsinh (a log that accepts negatives) stops hyperinflation outliers from swamping the linear model
        "logistic": make_pipeline(impute(), FunctionTransformer(np.arcsinh), StandardScaler(), LogisticRegression(max_iter=2000, C=0.5)),
        "random_forest": make_pipeline(impute(), RandomForestClassifier(
            n_estimators=300, max_depth=5, min_samples_leaf=3, random_state=SEED)),
        "xgboost": make_xgb(),
    }


def make_xgb() -> XGBClassifier:
    return XGBClassifier(max_depth=3, n_estimators=200, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                         reg_lambda=1.0, eval_metric="logloss", random_state=SEED)


def fit(model, rows: pd.DataFrame, features=FEATURES):
    return model.fit(rows[features], rows[TARGET].astype(int))


def proba(model, rows: pd.DataFrame, features=FEATURES) -> np.ndarray:
    return model.predict_proba(rows[features])[:, 1]


def best_threshold(y, p) -> float:
    """Probability cut-off with the highest F1 on validation."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    return float(thr[np.argmax(f1[:-1])])


def scores(y, p, threshold: float, is_prob: bool = True) -> dict:
    y, pred = np.asarray(y).astype(int), (np.asarray(p) >= threshold).astype(int)
    return {"n": len(y), "positives": int(y.sum()),
            "roc_auc": round(roc_auc_score(y, p), 3), "pr_auc": round(average_precision_score(y, p), 3),
            "precision": round(precision_score(y, pred, zero_division=0), 3),
            "recall": round(recall_score(y, pred), 3), "f1": round(f1_score(y, pred), 3),
            "brier": round(brier_score_loss(y, p), 3) if is_prob else None, "threshold": round(threshold, 3)}


def auc_interval(rows: pd.DataFrame, p: np.ndarray, n: int = 1000) -> list[float]:
    """95% bootstrap interval for ROC-AUC, resampling whole countries (their years are not independent)."""
    rng = np.random.default_rng(SEED)
    y, idx = rows[TARGET].values, list(rows.reset_index(drop=True).groupby("iso3").indices.values())
    out = []
    for _ in range(n):
        s = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        if 0 < y[s].sum() < len(s):
            out.append(roc_auc_score(y[s], p[s]))
    return [round(float(q), 3) for q in np.percentile(out, [2.5, 97.5])]


def gain_interval(y, p, base, countries, n: int = 1000) -> dict:
    """ROC-AUC gain of p over base on the same rows, with a 95% country-level bootstrap interval."""
    rng = np.random.default_rng(SEED)
    idx = list(pd.Series(range(len(y))).groupby(np.asarray(countries)).indices.values())
    out = []
    for _ in range(n):
        s = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        if 0 < y[s].sum() < len(s):
            out.append(roc_auc_score(y[s], p[s]) - roc_auc_score(y[s], base[s]))
    return {"gain": round(roc_auc_score(y, p) - roc_auc_score(y, base), 3),
            "ci95": [round(float(q), 3) for q in np.percentile(out, [2.5, 97.5])]}


def evaluate(lab: pd.DataFrame) -> dict:
    train = lab[lab["year"] < COVID_YEAR]
    val = lab[lab["year"].between(2020, 2021)]
    test = lab[lab["year"].between(2022, 2024)].reset_index(drop=True)
    trainval = pd.concat([train, val])
    result = {"classification": {}, "split": {"train": len(train), "val": len(val), "test": len(test)},
              "features": FEATURES, "feature_groups": GROUPS}

    # naive rule every model has to beat: "inflation is high now, so trouble next year"
    fill = train["inflation"].median()
    nv, nt = val["inflation"].fillna(fill), test["inflation"].fillna(fill)
    t = best_threshold(val[TARGET], nv)
    result["classification"]["naive_inflation"] = {"val": scores(val[TARGET], nv, t, False),
                                                   "test": scores(test[TARGET], nt, t, False)}
    result["classification"]["naive_inflation"]["test"]["roc_auc_ci95"] = auc_interval(test, nt.values)
    test_p = {"naive_inflation": nt.values}
    for name, model in make_models().items():
        pv = proba(fit(model, train), val)
        t = best_threshold(val[TARGET], pv)
        pt = test_p[name] = proba(fit(model, trainval), test)
        result["classification"][name] = {"val": scores(val[TARGET], pv, t), "test": scores(test[TARGET], pt, t)}
        result["classification"][name]["test"]["roc_auc_ci95"] = auc_interval(test, pt)
    result["threshold"] = result["classification"]["xgboost"]["val"]["threshold"]
    result["brier_base_rate"] = round(brier_score_loss(test[TARGET], np.full(len(test), trainval[TARGET].mean())), 3)

    # where does the skill come from? same test rows, different questions (ROC-AUC)
    calm = (test["inflation"] <= 10).values
    asia = test["iso3"].isin(ASIA_PACIFIC).values
    g, i = test["growth_hit_next"].notna().values, test["inflation_hit_next"].notna().values
    views = {"growth_drop_only": (g, "growth_hit_next"), "high_inflation_only": (i, "inflation_hit_next"),
             "new_disruptions_inflation_now_under_10": (calm, TARGET), "asia_pacific": (asia, TARGET)}
    result["test_breakdown_roc_auc"] = {
        v: {"n": int(m.sum()), "positives": int(test.loc[m, col].sum()),
            **{k: round(roc_auc_score(test.loc[m, col], p[m]), 3) for k, p in test_p.items()}}
        for v, (m, col) in views.items()}

    result["xgboost_gain_over_naive_roc_auc"] = {
        v: gain_interval(test.loc[m, col].values, test_p["xgboost"][m], test_p["naive_inflation"][m], test.loc[m, "iso3"])
        for v, (m, col) in {"all_test_rows": (np.ones(len(test), bool), TARGET), **views}.items()}

    # does each dataset help? XGBoost with groups added one at a time
    result["ablation_xgboost"], feats = {}, []
    for group, cols in GROUPS.items():
        feats = feats + cols
        result["ablation_xgboost"]["+ " + group] = {
            "val_roc_auc": round(roc_auc_score(val[TARGET], proba(fit(make_xgb(), train, feats), val, feats)), 3),
            "test_roc_auc": round(roc_auc_score(test[TARGET], proba(fit(make_xgb(), trainval, feats), test, feats)), 3)}

    # sensitivity: what if the COVID rows had been kept in training?
    with_covid = fit(make_xgb(), lab[lab["year"] <= 2021])
    result["xgboost_test_if_covid_kept"] = scores(test[TARGET], proba(with_covid, test), result["threshold"])
    return result


# the 24 countries of the first prototype, so old and new scope can be compared (PRK has no economic data)
ASIA_PACIFIC = ("AFG AUS BGD CHN IDN IND JPN KHM KOR LAO LKA MDV MMR MNG MYS NPL NZL PAK PHL PNG PRK THA TLS VNM").split()


def main() -> None:
    ART.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(TABLE_PATH)
    lab = df[df[TARGET].notna()]
    metrics = evaluate(lab)
    usable = lab[lab["year"] != COVID_YEAR]

    # ---- forecasts: each year is predicted by a model that only saw labels known by then ----
    # (row t is predicted from rows <= t-1, whose labels are events up to year t)
    parts = []
    for year in range(FIRST_BACKTEST_YEAR, int(df["year"].max()) + 1):
        rows = df[df["year"] == year]
        model = fit(make_xgb(), usable[usable["year"] < year])
        parts.append(pd.Series(proba(model, rows), index=rows.index))
    final = model  # the last one, trained on everything up to 2024, makes the live forecast
    pred = df[["iso3", "country", "year", "is_forecast_row"]].copy()
    pred["alert_prob"] = pd.concat(parts).astype(float).round(4)
    pred["fragility_score"] = (pred["alert_prob"] * 100).round(1)
    pred["alert"] = (pred["alert_prob"] >= metrics["threshold"]).astype(float).where(pred["alert_prob"].notna())
    has_forecast = set(pred.loc[pred["is_forecast_row"], "iso3"])
    metrics["no_forecast_missing_data"] = sorted(set(df["country"]) - set(pred.loc[pred["is_forecast_row"], "country"]))
    pred = pred[pred["iso3"].isin(has_forecast)]
    pred.to_csv(PRED_PATH, index=False)

    joblib.dump(final, ART / "alert_xgboost.joblib")
    (ART / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # ---- SHAP: how much each feature pushed the forecast up or down (log-odds) ----
    live = df[df["is_forecast_row"]].reset_index(drop=True)
    sv = shap.TreeExplainer(final).shap_values(live[FEATURES])
    shap_df = pd.DataFrame(sv, columns=FEATURES)
    pd.concat([live[["iso3", "year"]], shap_df], axis=1).to_csv(ART / "shap_values.csv", index=False)
    shap.summary_plot(sv, live[FEATURES], plot_type="bar", show=False, max_display=15)
    plt.title("SentinX - what drives the forecasts (XGBoost, mean |SHAP|)")
    plt.xlabel("average impact on the prediction (log-odds)")
    plt.tight_layout()
    plt.savefig(ART / "shap_summary.png", dpi=150)
    plt.close()

    # ---- printout ----
    print("Rows:", metrics["split"], "| alert threshold:", metrics["threshold"])
    table = pd.DataFrame([{"model": m, "split": s, **v} for m, d in metrics["classification"].items() for s, v in d.items()])
    print(table.to_string(index=False, na_rep="-"))
    print("Brier if we always predicted the base rate:", metrics["brier_base_rate"])
    print("\nTest ROC-AUC by question:\n", pd.DataFrame(metrics["test_breakdown_roc_auc"]).T.to_string())
    print("\nXGBoost gain over naive rule:", json.dumps(metrics["xgboost_gain_over_naive_roc_auc"]))
    print("\nDatasets added one at a time:\n", pd.DataFrame(metrics["ablation_xgboost"]).T.to_string())
    print("\nIf COVID rows were kept:", metrics["xgboost_test_if_covid_kept"])
    print("\nTop SHAP drivers:\n", shap_df.abs().mean().sort_values(ascending=False).head(10).round(3).to_string())
    print("\nNo forecast (missing data):", metrics["no_forecast_missing_data"])
    fc = pred[pred["is_forecast_row"]].sort_values("fragility_score", ascending=False)
    print(f"{int(fc['alert'].sum())} of {len(fc)} countries on alert. Highest risk:")
    print(fc[["country", "year", "fragility_score", "alert"]].head(15).to_string(index=False))
    print(fc[fc["iso3"].isin(ASIA_PACIFIC)][["country", "fragility_score", "alert"]].to_string(index=False))


if __name__ == "__main__":
    main()
