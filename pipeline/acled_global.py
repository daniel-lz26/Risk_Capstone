"""
SentinX - worldwide ACLED monthly counts (HDX) -> one row per (iso3, year).

Input : data/raw/acled_hdx/{year}.csv   (pipeline/download_acled_hdx.py)
Output: data/processed/acled_global_country_year.csv

ACLED started covering regions at different times. A country-year that is absent means "not covered yet"
(left blank later), while a covered year with no events is a true zero.

    unrest         = ACLED "demonstration" events (protests + violent demonstrations)
    violent_events = ACLED "political_violence" events (battles, explosions, violence against civilians, mob violence)
    fatalities     = deaths in political-violence events
"civilian_targeting" is a subset of political violence, so it is not added on top.
"""
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw/acled_hdx")
OUT_PATH = Path("data/processed/acled_global_country_year.csv")
YEARS = range(2010, 2026)
COLS = ["location_code", "admin_level", "event_type", "events", "fatalities", "reference_period_start"]


def load_year(year: int) -> pd.DataFrame:
    # keep_default_na=False: "NA" style text must not be read as missing
    df = pd.read_csv(RAW_DIR / f"{year}.csv", usecols=COLS, encoding="utf-8", low_memory=False,
                     keep_default_na=False, na_values=[""])
    # each country is published at ONE admin level; if that ever changes, summing would double count
    if (df.groupby("location_code")["admin_level"].nunique() > 1).any():
        raise ValueError(f"{year}: a country appears at two admin levels")
    if df["reference_period_start"].str[:7].nunique() != 12:
        raise ValueError(f"{year}: not a full 12 months")
    ev = df.pivot_table(index="location_code", columns="event_type", values="events", aggfunc="sum")
    out = pd.DataFrame({"unrest": ev["demonstration"], "violent_events": ev["political_violence"]})
    out["fatalities"] = df[df["event_type"] == "political_violence"].groupby("location_code")["fatalities"].sum()
    return out.reset_index(names="iso3").assign(year=year)


def main() -> None:
    missing = [y for y in YEARS if not (RAW_DIR / f"{y}.csv").exists()]
    if missing:
        if OUT_PATH.exists():
            print(f"Raw files missing for {missing}; keeping the existing {OUT_PATH}")
            return
        raise SystemExit(f"Missing {missing}. Run: python pipeline/download_acled_hdx.py")
    df = pd.concat([load_year(y) for y in YEARS]).sort_values(["iso3", "year"])
    g = df.groupby("iso3")
    for c in ["unrest", "violent_events", "fatalities"]:
        prev = g[c].shift(1)
        df[f"{c}_yoy"] = ((df[c] - prev) / (prev + 1)).round(4)  # +1 avoids dividing by zero
    df.to_csv(OUT_PATH, index=False)
    print(f"Wrote {OUT_PATH}: {len(df)} rows, {df['iso3'].nunique()} countries/territories")
    print("Countries covered per year:", df.groupby("year").size().to_dict())


if __name__ == "__main__":
    main()
