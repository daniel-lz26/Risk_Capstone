"""
SentinX - merge all sources into the model table, build features and the target.

Input : data/processed/{wdi,acled_global,extra}_country_year.csv
Output: data/processed/model_table.csv

Usage (from repo root):
    python pipeline/merge.py
"""
from pathlib import Path

import country_converter as coco
import numpy as np
import pandas as pd

P = Path("data/processed")
OUT_PATH = P / "model_table.csv"

MACRO = ["gdp_growth", "inflation", "trade_pct_gdp", "export_growth", "manuf_pct_gdp",
         "fdi_pct_gdp", "log_gdp_pc", "unemployment"]
# published well after the year they describe, so row t uses the value for t-1
LATE = ["pol_stability", "gov_effectiveness", "rule_of_law",
        "food_prod_growth", "undernourishment", "food_import_share"]

SHORTFALL_PP = 3.0      # next-year growth this far below the trailing 3y mean -> disruption
INFLATION_ALERT = 10.0  # or next-year inflation above this
MIN_POPULATION = 500_000  # micro-states have extremely volatile statistics
FORECAST_YEAR = 2025    # latest complete feature year; forecasts are for the year after


def macro_features(wdi: pd.DataFrame) -> pd.DataFrame:
    """Lags, volatility and the target. Features of year t only use years <= t."""
    wdi = wdi.sort_values(["iso3", "year"]).reset_index(drop=True)
    wdi["log_gdp_pc"] = np.log(wdi["gdp_pc"])
    g = wdi.groupby("iso3")

    wdi["gdp_growth_vol3"] = g["gdp_growth"].transform(lambda s: s.rolling(3, min_periods=2).std())
    wdi["inflation_vol3"] = g["inflation"].transform(lambda s: s.rolling(3, min_periods=2).std())
    for c in MACRO:
        wdi[f"{c}_lag1"] = g[c].shift(1)

    # --- target: what happens in year t+1 ---
    growth_3y_mean = g["gdp_growth"].transform(lambda s: s.rolling(3, min_periods=2).mean())
    has_next = g["year"].shift(-1) == wdi["year"] + 1
    next_growth = g["gdp_growth"].shift(-1).where(has_next)
    next_inflation = g["inflation"].shift(-1).where(has_next)

    shortfall = growth_3y_mean - next_growth
    growth_hit, inflation_hit = shortfall > SHORTFALL_PP, next_inflation > INFLATION_ALERT
    # only label a row when BOTH conditions can be checked; otherwise rows with partial data could
    # only ever be labelled 1, which would bias the training set
    both_known = shortfall.notna() & next_inflation.notna()
    wdi["disruption_next"] = (growth_hit | inflation_hit).astype(float).where(both_known)
    # the two halves of the label, kept for evaluation only (never used as features)
    wdi["growth_hit_next"] = growth_hit.astype(float).where(shortfall.notna())
    wdi["inflation_hit_next"] = inflation_hit.astype(float).where(next_inflation.notna())
    return wdi


def main() -> None:
    acled = pd.read_csv(P / "acled_global_country_year.csv", keep_default_na=False, na_values=[""])
    extra = pd.read_csv(P / "extra_country_year.csv").sort_values(["iso3", "year"])

    # World Bank value first; where it is blank, use the IMF figure
    wdi = pd.read_csv(P / "wdi_country_year.csv").merge(
        extra[["iso3", "year", "inflation_fill", "gdp_growth_fill"]], on=["iso3", "year"], how="left", validate="1:1")
    for c in ["inflation", "gdp_growth"]:
        wdi[f"{c}_is_imf"] = wdi[c].isna() & wdi[f"{c}_fill"].notna()
        wdi[c] = wdi[c].fillna(wdi.pop(f"{c}_fill"))
    wdi = macro_features(wdi)

    extra["food_prod_growth"] = extra.groupby("iso3")["food_prod_index"].pct_change(fill_method=None) * 100
    extra[LATE] = extra.groupby("iso3")[LATE].shift(1)

    # WDI is the backbone; ACLED is left-joined, so "not covered by ACLED yet" stays blank instead of zero
    df = wdi.merge(extra.drop(columns=["food_prod_index", "inflation_fill", "gdp_growth_fill"]), on=["iso3", "year"], how="left", validate="1:1")
    df = df.merge(acled, on=["iso3", "year"], how="left", validate="1:1")
    for src, dst in [("unrest", "unrest_per_m"), ("fatalities", "fatalities_per_m"), ("violent_events", "violent_per_m")]:
        df[dst] = df[src] / df["population"] * 1e6

    cc = coco.CountryConverter().data.drop_duplicates("ISO3").set_index("ISO3")
    df.insert(1, "country", df["iso3"].map(cc["name_short"]))
    df.insert(2, "continent", df["iso3"].map(cc["continent"]))

    n0 = df["iso3"].nunique()
    df = df[df.groupby("iso3")["population"].transform("last") >= MIN_POPULATION]
    # Both core indicators are required. Without this rule XGBoost reads "inflation is blank" as a danger sign
    # and gave the USA an 86% risk. Countries that fail it (e.g. North Korea) get no score instead of a made-up one.
    df = df[df["gdp_growth"].notna() & df["inflation"].notna()]
    df["is_forecast_row"] = df["year"] == FORECAST_YEAR
    df = df.sort_values(["iso3", "year"]).reset_index(drop=True)
    df.to_csv(OUT_PATH, index=False)

    lab = df[df["disruption_next"].notna()]
    print(f"Wrote {OUT_PATH}: {len(df)} rows, {df['iso3'].nunique()} countries (of {n0}), {df['year'].min()}-{df['year'].max()}")
    print(f"  labelled rows: {len(lab)} | disruptions: {int(lab['disruption_next'].sum())} | forecast rows: {df['is_forecast_row'].sum()}")
    print("\nDisruption share by feature year (the event is the year AFTER):")
    print(lab.groupby("year")["disruption_next"].agg(["size", "sum", "mean"]).round(2).T.to_string())
    print("\nShare missing per column:")
    miss = df.drop(columns=["growth_hit_next", "inflation_hit_next"]).isna().mean().round(3)
    print(miss[miss > 0.02].sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()
