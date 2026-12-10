"""
SentinX - how many disruptions did the XGBoost alert catch, and how many false alarms did it raise? (test years 2022-2024)

Refits XGBoost on the training + validation years exactly as the final test in model/train.py does, applies the saved
alert threshold, and counts the four outcomes. Nothing is saved; the model in model/artifacts is not touched.

Usage (from repo root):
    python experiments/alert_counts.py
"""
import json
import sys

import pandas as pd

sys.path.insert(0, "model")
from train import COVID_YEAR, FEATURES, TARGET, make_xgb  # noqa: E402

df = pd.read_csv("data/processed/model_table.csv")
threshold = json.load(open("model/artifacts/metrics.json"))["threshold"]
lab = df[df[TARGET].notna()]
trainval = lab[(lab["year"] < COVID_YEAR) | lab["year"].between(2020, 2021)]
test = lab[lab["year"].between(2022, 2024)]

model = make_xgb().fit(trainval[FEATURES], trainval[TARGET].astype(int))
alert = model.predict_proba(test[FEATURES])[:, 1] >= threshold
disrupted = test[TARGET].astype(bool).values

caught, missed = int((alert & disrupted).sum()), int((~alert & disrupted).sum())
false_alarms, quiet = int((alert & ~disrupted).sum()), int((~alert & ~disrupted).sum())

print(f"XGBoost alerts on the test years 2022-2024 ({len(test)} country-years, alert at {threshold * 100:.1f} or higher)\n")
print(f"{'':22}{'Alert':>8}{'No alert':>10}")
print(f"{'Disrupted':22}{caught:>8}{missed:>10}")
print(f"{'Not disrupted':22}{false_alarms:>8}{quiet:>10}\n")
print(f"Caught {caught} of {caught + missed} disruptions ({caught / (caught + missed):.0%} recall)")
print(f"Raised {false_alarms} false alarms, so {caught / (caught + false_alarms):.0%} of alerts were correct (precision)")
