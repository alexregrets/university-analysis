"""Country scoring core for RQ2: where to study in 2028.

Invariants are pinned in tests/test_scoring.py. Run `python -m pytest -q`.
"""
import numpy as np
import pandas as pd


def fill_within_country(df, cols, country_col="Country", year_col="year"):
    """Carry each country's last observed value forward in time.

    Never fills from other countries or from a world median, and never fills
    backwards (a 2023 value must not appear in 2021). A country with no data
    stays NaN, so it drops out honestly instead of getting a made-up number.
    """
    out = df.sort_values([country_col, year_col]).copy()
    for c in cols:
        out[c] = out.groupby(country_col)[c].ffill()
    return out


def latest_observed(df, col, country_col="Country", year_col="Year"):
    """For each country: the most recent non-missing value of `col` and its year.

    The year column lets you see how stale each number is.
    """
    obs = df.dropna(subset=[col]).sort_values(year_col)
    last = obs.groupby(country_col).tail(1).set_index(country_col)
    return pd.DataFrame({col: last[col], f"{col}_year": last[year_col]})


def country_quality(unis, k=3, score_col="Overall Score", country_col="Country"):
    """Country quality = mean score of its k best universities.

    Mean over ALL universities punishes countries with many of them. Top-k
    does not: adding a weaker university never changes the score. Countries
    with fewer than k ranked universities are dropped, because their mean
    would rest on 1-2 schools and is not comparable.
    """
    rows = []
    for country, grp in unis.dropna(subset=[score_col]).groupby(country_col):
        top = grp[score_col].nlargest(k)
        if len(top) < k:
            continue
        rows.append({country_col: country, "quality": top.mean(), "n_unis": len(grp)})
    return pd.DataFrame(rows).set_index(country_col)


def zscore(df, cols):
    """Standardise columns to mean 0, std 1.

    Raises on a constant column (it would carry weight but no information)
    and on missing values (they must be handled upstream, explicitly).
    """
    out = pd.DataFrame(index=df.index)
    for c in cols:
        s = df[c]
        if s.isna().any():
            raise ValueError(f"column {c} has missing values")
        std = s.std(ddof=0)
        if not std > 0:
            raise ValueError(f"column {c} is constant, it cannot rank anything")
        out[c] = (s - s.mean()) / std
    return out


def _check_weights(weights):
    """Weights must be non-negative and sum to 1, so they read as shares."""
    total = sum(weights.values())
    if any(w < 0 for w in weights.values()) or not np.isclose(total, 1.0):
        raise ValueError(f"weights must be >= 0 and sum to 1, got {weights}")


def composite_score(z, weights, signs):
    """Weighted sum of z-scores. signs[c] = +1 if more is better, -1 if less is better."""
    _check_weights(weights)
    return sum(weights[c] * signs[c] * z[c] for c in weights)


def weight_sensitivity(z, weights, signs, n_draws=2000, concentration=20.0, seed=0):
    """How fragile is the ranking to the choice of weights?

    Draws weight vectors from a Dirichlet centred on `weights` (higher
    concentration = draws closer to the base weights), re-ranks countries for
    each draw, and reports rank percentiles and the share of draws in the top 3.
    """
    rng = np.random.default_rng(seed)
    cols = list(weights)
    alpha = np.array([weights[c] for c in cols]) * concentration
    draws = rng.dirichlet(alpha, size=n_draws)
    signed = z[cols].to_numpy() * np.array([signs[c] for c in cols])
    scores = signed @ draws.T                      # countries x draws
    ranks = (-scores).argsort(axis=0).argsort(axis=0) + 1
    return pd.DataFrame({
        "rank_median": np.median(ranks, axis=1),
        "rank_p10": np.percentile(ranks, 10, axis=1),
        "rank_p90": np.percentile(ranks, 90, axis=1),
        "share_top3": (ranks <= 3).mean(axis=1),
    }, index=z.index)
