"""
SentinX: Did the scores match reality?

Groups the 2022-2024 backtest scores into score bands and compares each band with what actually happened.
Reads the saved files only; nothing is retrained, so no existing output changes.

Input : data/processed/predictions.csv   (fragility_score, from the year-by-year forecast loop in model/train.py)
        data/processed/model_table.csv   (disruption_next, the real outcome, from pipeline/merge.py)

Usage (from repo root):
    python experiments/calibration.py
"""
import pandas as pd

BANDS = [0, 10, 20, 30, 50, 70, 90, 100]
LABELS = ["0-10", "10-20", "20-30", "30-50", "50-70", "70-90", "90-100"]

pred = pd.read_csv("data/processed/predictions.csv")
table = pd.read_csv("data/processed/model_table.csv")

# each 2022-2024 score was made by a model that only saw earlier years
rows = pred.merge(table[["iso3", "year", "disruption_next"]], on=["iso3", "year"])
rows = rows[rows["year"].between(2022, 2024) & rows["disruption_next"].notna()]

# right=True: a score of exactly 10.0 counts in the 0-10 band, not 10-20
rows["band"] = pd.cut(rows["fragility_score"], BANDS, labels=LABELS, include_lowest=True, right=True)
out = rows.groupby("band", observed=True).agg(cases=("iso3", "size"),
                                               average_score=("fragility_score", "mean"),
                                               actually_disrupted=("disruption_next", "mean"))
out["average_score"] = out["average_score"].round().astype(int)
out["actually_disrupted"] = (out["actually_disrupted"] * 100).round().astype(int).astype(str) + "%"

print(f"Scores compared with actual outcomes, 2022-2024 ({len(rows)} cases)")
print(out.to_string())