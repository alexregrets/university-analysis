"""Invariant tests for the country scoring core (src/scoring.py).

Each test pins one property the v1.0 notebook violated:
- missing values were filled with a world median (Australia got GDP per capita 6 947 $),
- a constant column got 61% of the weight and silently vanished after z-scoring,
- a country was judged by the mean rank of ALL its universities, so having many
  universities (Italy: 55) was punished.
"""
import numpy as np
import pandas as pd
import pytest

from src.scoring import (
    composite_score,
    country_quality,
    fill_within_country,
    latest_observed,
    weight_sensitivity,
    zscore,
)


# ---------- imputation never crosses country borders ----------

def test_fill_within_country_never_borrows_from_other_countries():
    df = pd.DataFrame({
        "Country": ["A", "A", "A", "B", "B"],
        "year": [2021, 2022, 2023, 2022, 2023],
        "gdp_pc": [100.0, np.nan, np.nan, np.nan, np.nan],
    })
    out = fill_within_country(df, ["gdp_pc"])
    # A carries its own last value forward
    assert out.loc[out.Country == "A", "gdp_pc"].tolist() == [100.0, 100.0, 100.0]
    # B never had data, so it stays missing instead of getting A's or a world median
    assert out.loc[out.Country == "B", "gdp_pc"].isna().all()


def test_fill_within_country_does_not_fill_backwards():
    df = pd.DataFrame({
        "Country": ["A", "A"],
        "year": [2021, 2022],
        "gdp_pc": [np.nan, 200.0],
    })
    out = fill_within_country(df, ["gdp_pc"])
    # a 2022 value must not leak into 2021: that would be using the future
    assert np.isnan(out.loc[out.year == 2021, "gdp_pc"].iloc[0])


def test_latest_observed_returns_value_and_its_year():
    df = pd.DataFrame({
        "Country": ["A", "A", "A"],
        "Year": [2022, 2023, 2024],
        "gdp_pc": [1.0, 2.0, np.nan],
    })
    out = latest_observed(df, "gdp_pc")
    assert out.loc["A", "gdp_pc"] == 2.0
    assert out.loc["A", "gdp_pc_year"] == 2023


# ---------- country quality: more universities must never hurt ----------

def _unis(country, scores):
    return pd.DataFrame({"Country": country, "Overall Score": scores})


def test_adding_a_weaker_university_does_not_lower_country_quality():
    base = _unis("IT", [62.0, 61.0, 59.0])
    more = pd.concat([base, _unis("IT", [30.0, 25.0, 20.0])])
    q_base = country_quality(base, k=3).loc["IT", "quality"]
    q_more = country_quality(more, k=3).loc["IT", "quality"]
    assert q_more == pytest.approx(q_base)


def test_country_with_fewer_than_k_universities_is_excluded_not_flattered():
    df = pd.concat([_unis("IT", [62.0, 61.0, 59.0]), _unis("QA", [70.0])])
    out = country_quality(df, k=3)
    assert "QA" not in out.index
    assert out.loc["IT", "n_unis"] == 3


# ---------- z-scores: a dead column is an error, not a silent zero ----------

def test_zscore_rejects_constant_column():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "edu": [4.206, 4.206, 4.206]})
    with pytest.raises(ValueError, match="edu"):
        zscore(df, ["a", "edu"])


def test_zscore_rejects_missing_values():
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0]})
    with pytest.raises(ValueError, match="a"):
        zscore(df, ["a"])


# ---------- composite: weights are explicit, cost counts against ----------

def _toy_z():
    return pd.DataFrame(
        {"quality": [1.0, 0.0, -1.0], "cost": [0.0, 0.0, 0.0]},
        index=["X", "Y", "Z"],
    )


def test_weights_must_sum_to_one():
    with pytest.raises(ValueError):
        composite_score(_toy_z(), {"quality": 0.5, "cost": 0.6}, {"quality": 1, "cost": -1})


def test_cost_enters_negatively():
    z = _toy_z()
    signs = {"quality": 1, "cost": -1}
    w = {"quality": 0.5, "cost": 0.5}
    before = composite_score(z, w, signs)
    z.loc["X", "cost"] = 1.0  # X gets more expensive
    after = composite_score(z, w, signs)
    assert after["X"] < before["X"]


def test_improving_a_good_feature_never_lowers_the_score():
    z = _toy_z()
    signs = {"quality": 1, "cost": -1}
    w = {"quality": 0.7, "cost": 0.3}
    before = composite_score(z, w, signs)
    z.loc["Z", "quality"] += 0.5
    after = composite_score(z, w, signs)
    assert after["Z"] > before["Z"]


# ---------- sensitivity: ranks are valid and reproducible ----------

def test_weight_sensitivity_ranks_are_in_range_and_seeded():
    z = pd.DataFrame(
        {"quality": [1.0, 0.2, -1.2], "cost": [0.5, -1.0, 0.5]},
        index=["X", "Y", "Z"],
    )
    w = {"quality": 0.6, "cost": 0.4}
    signs = {"quality": 1, "cost": -1}
    a = weight_sensitivity(z, w, signs, n_draws=500, seed=7)
    b = weight_sensitivity(z, w, signs, n_draws=500, seed=7)
    pd.testing.assert_frame_equal(a, b)
    assert a["rank_p10"].between(1, 3).all()
    assert a["rank_p90"].between(1, 3).all()
    assert (a["rank_p10"] <= a["rank_median"]).all()
    assert (a["rank_median"] <= a["rank_p90"]).all()
    assert a["share_top3"].between(0, 1).all()
