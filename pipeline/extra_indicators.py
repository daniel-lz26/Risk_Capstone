"""
SentinX - governance, food and public-finance indicators -> one row per (iso3, year).

Output: data/processed/extra_country_year.csv

    Governance : World Bank Worldwide Governance Indicators (API database 3), scale about -2.5 (weak) to +2.5 (strong)
    Food       : FAO series republished in World Bank WDI (API database 2)
    Finance    : IMF World Economic Outlook / World Bank, via the MetricsHour compilation (metricshour.com)
"""

from pathlib import Path

import pandas as pd

OUT_PATH = Path("data/processed/extra_country_year.csv")
METRICSHOUR = Path("data/raw/metricshour/metricshour_global_economic_indicators.csv")
YEARS = range(2009, 2026)  # one year earlier than the panel, because these get lagged

GOVERNANCE = {"GOV_WGI_PV.EST": "pol_stability", "GOV_WGI_GE.EST": "gov_effectiveness", "GOV_WGI_RL.EST": "rule_of_law"}
FOOD = {"AG.PRD.FOOD.XD": "food_prod_index", "SN.ITK.DEFC.ZS": "undernourishment", "TM.VAL.FOOD.ZS.UN": "food_import_share"}
FINANCE = {
    "government_debt_gdp_pct": "gov_debt",
    "current_account_gdp_pct": "current_account",
    # only used by merge.py to fill gaps in the World Bank series (e.g. Argentina, Venezuela, USA 2025)
    "inflation_pct": "inflation_fill",
    "gdp_growth_pct": "gdp_growth_fill",
}


def fetch(series: dict, db: int) -> pd.DataFrame:
    import wbgapi as wb

    parts = []
    for code, name in series.items():
        wide = wb.data.DataFrame(code, time=YEARS, db=db)
        wide.columns = [int(str(c).replace("YR", "")) for c in wide.columns]
        wide.index.name = "iso3"
        parts.append(wide.reset_index().melt("iso3", var_name="year", value_name=name).set_index(["iso3", "year"]))
    return pd.concat(parts, axis=1)


def finance() -> pd.DataFrame:
    df = pd.read_csv(METRICSHOUR, keep_default_na=False, na_values=[""], low_memory=False)
    # years after 2025 in this file are IMF projections -> never used
    df = df[df["indicator"].isin(FINANCE) & (df["period_type"] == "annual") & df["year"].isin(YEARS)]
    out = df.pivot(index=["country_code3", "year"], columns="indicator", values="value").rename(columns=FINANCE)
    out.index.names = ["iso3", "year"]
    return out


def main() -> None:
    try:
        df = pd.concat([fetch(GOVERNANCE, 3), fetch(FOOD, 2), finance()], axis=1).sort_index().reset_index()
    except Exception as e:  # offline, or a teammate without the MetricsHour download
        if OUT_PATH.exists():
            print(f"Could not refresh ({e}); keeping the existing {OUT_PATH}")
            return
        raise
    df.to_csv(OUT_PATH, index=False)
    print(f"Wrote {OUT_PATH}: {len(df)} rows. Values available per year:")
    print(df.groupby("year").count().drop(columns="iso3").to_string())


if __name__ == "__main__":
    main()
