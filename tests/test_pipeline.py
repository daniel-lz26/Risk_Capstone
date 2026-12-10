"""Checks on the label rule and the published forecasts (run from repo root: pytest)."""

import json

import pandas as pd
import pytest

from pipeline.merge import macro_features

BASE = {"gdp_pc": 1000.0, "trade_pct_gdp": 50.0, "export_growth": 1.0, "manuf_pct_gdp": 10.0, "fdi_pct_gdp": 1.0, "unemployment": 5.0}


def label(next_growth, next_inflation):
    """Three normal years (4% growth, 3% inflation), then the given fourth year."""
    rows = [
        {"iso3": "AAA", "year": 2011 + i, "gdp_growth": g, "inflation": p, **BASE}
        for i, (g, p) in enumerate([(4, 3), (4, 3), (4, 3), (next_growth, next_inflation)])
    ]
    return macro_features(pd.DataFrame(rows)).loc[2, "disruption_next"]


@pytest.mark.parametrize(
    "growth, inflation, expected",
    [
        (4, 3, 0),  # nothing happens
        (1.5, 3, 0),  # 2.5 points below trend: not enough
        (0.5, 3, 1),  # 3.5 points below trend
        (4, 11, 1),  # inflation above 10%
    ],
)
def test_label_rule(growth, inflation, expected):
    assert label(growth, inflation) == expected


def test_no_label_when_a_condition_cannot_be_checked():
    assert pd.isna(label(0.0, None))


def test_score_is_the_probability_and_matches_the_alert():
    pred = pd.read_csv("data/processed/predictions.csv").dropna(subset=["alert_prob"])
    threshold = json.load(open("model/artifacts/metrics.json"))["threshold"]
    assert ((pred["fragility_score"] - pred["alert_prob"] * 100).abs() <= 0.051).all()
    assert (pred["alert"] == (pred["alert_prob"] >= threshold)).all()


def test_every_scored_country_has_growth_and_inflation():
    table = pd.read_csv("data/processed/model_table.csv")
    assert table[["gdp_growth", "inflation"]].notna().all().all()
    assert not table.duplicated(["iso3", "year"]).any()
