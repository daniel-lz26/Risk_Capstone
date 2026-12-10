"""
SentinX - do the SHAP explanations stay the same when the model is retrained? (reporting only, nothing is tuned)

Retrains the live forecast model with 20 other random seeds, explains the current forecasts with TreeSHAP each time,
and compares the result with the saved model in model/artifacts/alert_xgboost.joblib:
    - overall drivers   : are the top 5 features (by mean |SHAP|) the same?
    - per-country drivers: is each country's strongest driver the same, and how many of its top 5 are shared?
    - scores and alerts : how much do the scores move, and does any country switch alert on or off?

Usage (from repo root):
    python experiments/shap_stability.py
"""
import json
import sys

import joblib
import numpy as np
import pandas as pd
import shap

sys.path.insert(0, "model")
from train import COVID_YEAR, FEATURES, TARGET, make_xgb  # noqa: E402

SEEDS = range(20)
TOP = 5  # the dashboard's "Score drivers" panel shows the five strongest factors

df = pd.read_csv("data/processed/model_table.csv")
threshold = json.load(open("model/artifacts/metrics.json"))["threshold"]
live = df[df["is_forecast_row"]].reset_index(drop=True)
# same training rows as the live model in model/train.py: every labelled year except the COVID year
train = df[df[TARGET].notna() & (df["year"] != COVID_YEAR)]


def explain(model):
    """Forecast probabilities and the SHAP table (one row per country) for the current forecasts."""
    prob = model.predict_proba(live[FEATURES])[:, 1]
    return prob, pd.DataFrame(shap.TreeExplainer(model).shap_values(live[FEATURES]), columns=FEATURES)


def top_features(sv: pd.DataFrame) -> list[str]:
    return sv.abs().mean().sort_values(ascending=False).index[:TOP].tolist()


def top_per_country(sv: pd.DataFrame) -> list[list[str]]:
    return [row.abs().sort_values(ascending=False).index[:TOP].tolist() for _, row in sv.iterrows()]


base_prob, base_sv = explain(joblib.load("model/artifacts/alert_xgboost.joblib"))
base_top, base_country = top_features(base_sv), top_per_country(base_sv)
base_alert = base_prob >= threshold

rows, in_top = [], pd.Series(0, index=FEATURES)
for seed in SEEDS:
    model = make_xgb().set_params(random_state=seed).fit(train[FEATURES], train[TARGET].astype(int))
    prob, sv = explain(model)
    seed_top, seed_country = top_features(sv), top_per_country(sv)
    in_top[seed_top] += 1
    rows.append({
        "same_top_driver": np.mean([a[0] == b[0] for a, b in zip(base_country, seed_country)]),
        "shared_top5": np.mean([len(set(a) & set(b)) for a, b in zip(base_country, seed_country)]),
        "score_change": np.abs(prob - base_prob).mean() * 100,
        "max_score_change": np.abs(prob - base_prob).max() * 100,
        "alert_switches": int(((prob >= threshold) != base_alert).sum()),
    })
r = pd.DataFrame(rows)

print(f"SHAP stability over {len(SEEDS)} retrains, {len(live)} current forecasts\n")
print(f"Overall drivers: mean |SHAP| in the saved model, and how often each feature is in the top {TOP} of a retrain")
base_mean = base_sv.abs().mean()
for f in base_mean.sort_values(ascending=False).index:
    if f in base_top or in_top[f]:
        mark = "*" if f in base_top else " "
        print(f"  {mark} {f:22} {base_mean[f]:.3f}   {in_top[f]}/{len(SEEDS)}")
print(f"  (* = in the saved model's top {TOP})")
print(f"\nPer country, mean (min-max) over {len(SEEDS)} retrains:")
print(f"  same strongest driver        {r['same_top_driver'].mean():.0%} ({r['same_top_driver'].min():.0%}-{r['same_top_driver'].max():.0%})")
print(f"  top {TOP} drivers shared          {r['shared_top5'].mean():.1f} of {TOP} ({r['shared_top5'].min():.1f}-{r['shared_top5'].max():.1f})")
print(f"  average score change         {r['score_change'].mean():.1f} points ({r['score_change'].min():.1f}-{r['score_change'].max():.1f})")
print(f"  largest score change         {r['max_score_change'].max():.1f} points")
print(f"  countries switching alert    {r['alert_switches'].mean():.1f} of {len(live)} ({r['alert_switches'].min()}-{r['alert_switches'].max()})")
