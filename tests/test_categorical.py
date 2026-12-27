from typing import Any, cast

import numpy as np
import pandas as pd
import polars as pl
import pytest

from trendfilterpy import (
    FittedData,
    GammaLogLink,
    GaussianIdentityLink,
    LossName,
    TrendFilterRegressor,
    TrendFilterRegressorCV,
    VariableData,
)
from trendfilterpy.solvers import compute_lam_max


def make_mixed_data(
    n: int = 300, seed: int = 0, family: str = "gamma"
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict[str, float], dict[int, float]]:
    """Simulate mixed continuous + categorical data with one noise categorical feature."""
    rng = np.random.default_rng(seed)
    x_cont = rng.permutation(np.linspace(-2.0, 2.0, n))

    multi_effects = {"A": -0.6, "B": -0.1, "C": 0.2, "D": 0.7}
    cat_multi = rng.choice(list(multi_effects), size=n)

    bin_effects = {0: -0.25, 1: 0.25}
    cat_bin = rng.choice([0, 1], size=n)

    cat_noise = rng.choice(["low", "mid", "high"], size=n)

    eta = (
        0.5
        + 0.6 * np.abs(x_cont)
        + np.array([multi_effects[c] for c in cat_multi])
        + np.array([bin_effects[c] for c in cat_bin])
    )

    if family == "gamma":
        mu = np.exp(eta)
        y = rng.gamma(shape=30.0, scale=mu / 30.0)
    else:
        mu = eta
        y = rng.normal(loc=mu, scale=0.2)

    df = pd.DataFrame(
        {"x_cont": x_cont, "cat_multi": pd.Categorical(cat_multi), "cat_bin": cat_bin, "cat_noise": cat_noise}
    )
    return df, y, mu, multi_effects, bin_effects


def test_variable_data_and_fitted_data_categorical() -> None:
    """Categorical VariableData preserves labels/rejects missing values; FittedData respects unknown_categories."""
    vd_str = VariableData.from_vals(np.array(["b", "a", "b", "c"]), is_categorical=True)
    assert vd_str.is_categorical
    assert list(vd_str.unique_vals) == ["a", "b", "c"]
    np.testing.assert_array_equal(vd_str.counts, [1, 2, 1])

    # Mixed-type object array fallback (unsortable types)
    vd_mixed = VariableData.from_vals(np.array(["a", 1, "a", 2], dtype=object), is_categorical=True)
    assert list(vd_mixed.unique_vals) == ["a", 1, 2]
    np.testing.assert_array_equal(vd_mixed.counts, [2, 1, 1])

    for bad in (np.array(["a", None, "b"], dtype=object), np.array([1.0, np.nan, 2.0])):
        with pytest.raises(ValueError, match="missing"):
            VariableData.from_vals(bad, is_categorical=True)

    vd = VariableData.from_vals(np.array(["a", "b", "a", "c"]), is_categorical=True)
    fitted = np.array([-0.5, 0.25, -0.5, 0.75])

    comp_zero = FittedData.from_vals(k=1, var_data=vd, fitted_vals=fitted, unknown_categories="zero")
    np.testing.assert_allclose(comp_zero.predict(np.array(["c", "a", "unseen", "b"])), [0.75, -0.5, 0.0, 0.25])

    comp_err = FittedData.from_vals(k=1, var_data=vd, fitted_vals=fitted, unknown_categories="error")
    np.testing.assert_allclose(comp_err.predict(np.array(["b", "a"])), [0.25, -0.5])
    with pytest.raises(ValueError, match="unknown category"):
        comp_err.predict(np.array(["a", "unseen"]))


@pytest.mark.parametrize(("k", "family"), [(1, "gamma"), (2, "gaussian")])
def test_mixed_continuous_and_categorical_recovery(k: int, family: LossName) -> None:
    """Model recovers continuous, multi-level, and binary categorical effects, drops noise, and zeros at lam_max."""
    df, y, mu, multi_effects, bin_effects = make_mixed_data(n=300, seed=42, family=family)
    model = TrendFilterRegressor(k=k, lam=0.01, loss=family, categorical_features=[1, 2, 3]).fit(df, y)

    np.testing.assert_array_equal(model.is_categorical_, [False, True, True, True])
    assert 1.0 - np.var(model.predict(df) - mu) / np.var(mu) > 0.85

    comps = model.predict_components(df)
    assert comps.shape == df.shape
    np.testing.assert_allclose(comps.mean(axis=0), 0.0, atol=1e-7)
    np.testing.assert_allclose(comps[:, 1:].mean(axis=0), 0.0, atol=1e-12)

    true_multi = np.array([multi_effects[c] for c in df["cat_multi"]])
    true_bin = np.array([bin_effects[c] for c in df["cat_bin"]])
    assert np.corrcoef(comps[:, 1], true_multi)[0, 1] > 0.98
    assert np.corrcoef(comps[:, 2], true_bin)[0, 1] > 0.98
    norms = np.linalg.norm(comps, axis=0)
    assert norms[3] < 0.25 * norms[:3].min()

    loss_obj = GammaLogLink() if family == "gamma" else GaussianIdentityLink()
    var_data = [
        VariableData.from_vals(df.iloc[:, j].to_numpy(), is_categorical=bool(model.is_categorical_[j]))
        for j in range(df.shape[1])
    ]
    lam_max = compute_lam_max(var_data, y, loss_obj)
    null_model = TrendFilterRegressor(k=k, lam=lam_max * 1.01, loss=family, categorical_features=[1, 2, 3]).fit(df, y)
    np.testing.assert_allclose(null_model.predict_components(df), 0.0, atol=1e-12)


def test_categorical_relabeling_and_sample_weight_invariance() -> None:
    """Relabeling categories or replacing sample weights with replicated rows yields identical fits."""
    df, y, _, _, _ = make_mixed_data(n=120, seed=7, family="gaussian")

    df_relabeled = df.copy()
    df_relabeled["cat_multi"] = df["cat_multi"].map({"A": "z", "B": "a", "C": "m", "D": "b"}).astype(str)
    df_relabeled["cat_bin"] = df["cat_bin"].map({0: "no", 1: "yes"})

    m1 = TrendFilterRegressor(k=1, lam=0.02, loss="gaussian", categorical_features=[1, 2, 3]).fit(df, y)
    m2 = TrendFilterRegressor(k=1, lam=0.02, loss="gaussian", categorical_features=[1, 2, 3]).fit(df_relabeled, y)
    np.testing.assert_allclose(m1.intercept_, m2.intercept_, atol=1e-10)
    np.testing.assert_allclose(m1.predict_components(df), m2.predict_components(df_relabeled), atol=1e-10)

    rng = np.random.default_rng(11)
    mult = rng.integers(1, 4, size=len(df))
    df_rep = df.iloc[np.repeat(np.arange(len(df)), mult)].reset_index(drop=True)
    m_w = TrendFilterRegressor(k=1, lam=0.03, loss="gaussian", categorical_features=[1, 2, 3]).fit(
        df, y, sample_weight=mult.astype(float)
    )
    m_r = TrendFilterRegressor(k=1, lam=0.03, loss="gaussian", categorical_features=[1, 2, 3]).fit(
        df_rep, np.repeat(y, mult)
    )
    np.testing.assert_allclose(m_w.intercept_, m_r.intercept_, atol=1e-6)
    np.testing.assert_allclose(m_w.predict(df), m_r.predict(df), atol=1e-6)


def test_polars_all_categorical_and_inspection_methods() -> None:
    """Polars inputs, all-categorical datasets with k >= 1, get_knots, and marginal_effects work cleanly."""
    df_pd, y, _, _, _ = make_mixed_data(n=150, seed=5, family="gamma")
    df_pl = pl.DataFrame(
        {
            "x_cont": df_pd["x_cont"].to_numpy(),
            "cat_multi": df_pd["cat_multi"].astype(str).to_numpy(),
            "cat_bin": df_pd["cat_bin"].to_numpy(),
            "cat_noise": df_pd["cat_noise"].to_numpy(),
        }
    ).with_columns(pl.col("cat_multi").cast(pl.Categorical))

    model = TrendFilterRegressor(k=1, lam=0.02, loss="gamma", categorical_features=[1, 2, 3]).fit(df_pl, y)
    assert list(model.feature_names_in_) == ["x_cont", "cat_multi", "cat_bin", "cat_noise"]
    np.testing.assert_allclose(model.predict(df_pl), model.predict(df_pd), atol=1e-12)

    knots = model.get_knots()
    assert len(knots) == 4 and all(knots[j].size == 0 for j in (1, 2, 3))

    effects = model.marginal_effects()
    assert effects[1].feature_name == "cat_multi"
    assert set(effects[1].x.tolist()) == {"A", "B", "C", "D"}
    np.testing.assert_allclose(effects[1].response, np.exp(model.intercept_ + effects[1].component))

    # All-categorical dataset with binary column and k=2
    rng = np.random.default_rng(0)
    c0 = rng.choice(["x", "y"], size=120)
    c1 = rng.choice(["p", "q", "r"], size=120)
    X_cat = np.column_stack([c0, c1]).astype(object)
    y_cat = (c0 == "y").astype(float) * 1.5 + (c1 == "r").astype(float) * 2.0 + rng.normal(0.0, 0.1, size=120)
    m_cat = TrendFilterRegressor(k=2, lam=0.01, loss="gaussian", categorical_features=[0, 1]).fit(X_cat, y_cat)
    assert 1.0 - np.var(m_cat.predict(X_cat) - y_cat) / np.var(y_cat) > 0.95


def test_cv_with_categorical_features_and_unseen_val_level() -> None:
    """TrendFilterRegressorCV handles categoricals with default/custom scorers and rare validation-only levels."""
    df, y, mu, _, _ = make_mixed_data(n=150, seed=9, family="gaussian")

    cv_model = TrendFilterRegressorCV(
        k=1, n_lams=4, eps=1e-2, cv=3, loss="gaussian", categorical_features=[1, 2, 3], max_iter=60
    ).fit(df, y)
    assert cv_model.lam_ > 0
    np.testing.assert_array_equal(cv_model.is_categorical_, [False, True, True, True])
    assert 1.0 - np.var(cv_model.predict(df) - mu) / np.var(mu) > 0.85

    # Custom scorer + rare category appearing only in fold 0 validation split
    df_rare = df.copy()
    cat_col = df_rare["cat_multi"].astype(str).to_numpy()
    cat_col[:3] = "RARE"
    df_rare["cat_multi"] = cat_col

    cv_scored = TrendFilterRegressorCV(
        k=1,
        n_lams=3,
        eps=1e-2,
        cv=3,
        loss="gaussian",
        scoring="neg_mean_squared_error",
        categorical_features=[1, 2, 3],
        unknown_categories="zero",
        max_iter=60,
    ).fit(df_rare, y)
    assert cv_scored.lam_ > 0 and np.all(np.isfinite(cv_scored.cv_scores_))
    assert np.all(np.isfinite(cv_scored.predict(df_rare)))


def test_categorical_validation_errors() -> None:
    """Invalid categorical_features specs, constant columns, missing values, and unknown categories raise errors."""
    df, y, _, _, _ = make_mixed_data(n=60, seed=0, family="gaussian")

    df_const = df.copy()
    df_const["cat_bin"] = 1
    with pytest.raises(ValueError, match="requires at least 2"):
        TrendFilterRegressor(k=1, lam=0.1, loss="gaussian", categorical_features=[1, 2, 3]).fit(df_const, y)

    df_fold_const = df.copy()
    bin_vals = np.zeros(len(df), dtype=int)
    bin_vals[:5] = 1
    df_fold_const["cat_bin"] = bin_vals
    with pytest.raises(ValueError, match="in CV fold 0"):
        TrendFilterRegressorCV(k=1, n_lams=3, cv=3, loss="gaussian", categorical_features=[1, 2, 3]).fit(
            df_fold_const, y
        )

    for bad_spec in ("from_dtype", ["cat_multi"], [True], [1.5], [-1], [4], [1, 1]):
        with pytest.raises(ValueError):
            TrendFilterRegressor(k=1, lam=0.1, loss="gaussian", categorical_features=cast(Any, bad_spec)).fit(df, y)

    with pytest.raises(ValueError, match="could not be converted to float64"):
        TrendFilterRegressor(k=1, lam=0.1, loss="gaussian", categorical_features=[2]).fit(df, y)

    df_nan = df.copy()
    df_nan["cat_noise"] = df_nan["cat_noise"].astype(object)
    df_nan.iloc[0, 3] = None
    with pytest.raises(ValueError, match="missing"):
        TrendFilterRegressor(k=1, lam=0.1, loss="gaussian", categorical_features=[1, 2, 3]).fit(df_nan, y)

    model_err = TrendFilterRegressor(
        k=1, lam=0.1, loss="gaussian", categorical_features=[1, 2, 3], unknown_categories="error"
    ).fit(df, y)
    with pytest.raises(ValueError, match="missing"):
        model_err.predict(df_nan)

    df_unseen = df.iloc[:5].copy()
    df_unseen["cat_noise"] = "brand_new_level"
    with pytest.raises(ValueError, match="unknown category"):
        model_err.predict(df_unseen)
