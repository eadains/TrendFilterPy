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
    n: int = 500, seed: int = 0, family: str = "gamma"
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict[str, float], dict[int, float]]:
    """Simulate mixed continuous + categorical data with one noise categorical feature.

    Columns:
    - 0: ``x_cont`` continuous in [-2, 2] with effect ``0.6 * abs(x)``
    - 1: ``cat_multi`` 4-level string categorical with distinct effects
    - 2: ``cat_bin`` binary integer categorical (0/1) with effect
    - 3: ``cat_noise`` 3-level string categorical with zero true effect
    """
    rng = np.random.default_rng(seed)
    x_cont = rng.uniform(-2.0, 2.0, size=n)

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
        shape = 30.0
        y = rng.gamma(shape=shape, scale=mu / shape)
    else:
        mu = eta
        y = rng.normal(loc=mu, scale=0.2)

    df = pd.DataFrame(
        {"x_cont": x_cont, "cat_multi": pd.Categorical(cat_multi), "cat_bin": cat_bin, "cat_noise": cat_noise}
    )
    return df, y, mu, multi_effects, bin_effects


def test_variable_data_categorical_labels_and_missing() -> None:
    """Categorical VariableData preserves labels and rejects missing values."""
    vd_str = VariableData.from_vals(np.array(["b", "a", "b", "c"]), is_categorical=True)
    assert vd_str.is_categorical
    assert list(vd_str.unique_vals) == ["a", "b", "c"]
    np.testing.assert_array_equal(vd_str.counts, [1, 2, 1])

    # Mixed-type object array fallback (unsortable types)
    vd_mixed = VariableData.from_vals(np.array(["a", 1, "a", 2], dtype=object), is_categorical=True)
    assert list(vd_mixed.unique_vals) == ["a", 1, 2]
    np.testing.assert_array_equal(vd_mixed.counts, [2, 1, 1])

    with pytest.raises(ValueError, match="missing"):
        VariableData.from_vals(np.array(["a", None, "b"], dtype=object), is_categorical=True)

    with pytest.raises(ValueError, match="missing"):
        VariableData.from_vals(np.array([1.0, np.nan, 2.0]), is_categorical=True)


def test_fitted_data_categorical_predict_unknown_policies() -> None:
    """Categorical FittedData looks up seen categories and respects unknown_categories."""
    x = np.array(["a", "b", "a", "c"])
    vd = VariableData.from_vals(x, is_categorical=True)
    fitted = np.array([-0.5, 0.25, -0.5, 0.75])

    comp_zero = FittedData.from_vals(k=1, var_data=vd, fitted_vals=fitted, unknown_categories="zero")
    preds = comp_zero.predict(np.array(["c", "a", "unseen", "b"]))
    np.testing.assert_allclose(preds, [0.75, -0.5, 0.0, 0.25])

    comp_err = FittedData.from_vals(k=1, var_data=vd, fitted_vals=fitted, unknown_categories="error")
    np.testing.assert_allclose(comp_err.predict(np.array(["b", "a"])), [0.25, -0.5])
    with pytest.raises(ValueError, match="unknown category"):
        comp_err.predict(np.array(["a", "unseen"]))


@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize("family", ["gamma", "gaussian"])
def test_mixed_continuous_and_categorical_recovery(k: int, family: LossName) -> None:
    """Model recovers continuous, multi-level, and binary categorical effects and drops noise."""
    df, y, mu, multi_effects, bin_effects = make_mixed_data(n=500, seed=42, family=family)
    model = TrendFilterRegressor(k=k, lam=0.01, loss=family, categorical_features=[1, 2, 3]).fit(df, y)

    np.testing.assert_array_equal(model.is_categorical_, [False, True, True, True])
    preds = model.predict(df)
    assert 1.0 - np.var(preds - mu) / np.var(mu) > 0.85

    comps = model.predict_components(df)
    assert comps.shape == df.shape
    # Every component is centered to mean zero over training data
    np.testing.assert_allclose(comps.mean(axis=0), 0.0, atol=1e-7)
    np.testing.assert_allclose(comps[:, 1:].mean(axis=0), 0.0, atol=1e-12)

    # Check recovery of categorical effects (up to centering)
    true_multi = np.array([multi_effects[c] for c in df["cat_multi"]])
    true_bin = np.array([bin_effects[c] for c in df["cat_bin"]])
    assert np.corrcoef(comps[:, 1], true_multi)[0, 1] > 0.98
    assert np.corrcoef(comps[:, 2], true_bin)[0, 1] > 0.98

    # Noise categorical should have much smaller norm than informative features
    norms = np.linalg.norm(comps, axis=0)
    assert norms[3] < 0.25 * norms[:3].min()

    # At compute_lam_max, every component (continuous and categorical) is shrunk to identically zero
    loss_obj = GammaLogLink() if family == "gamma" else GaussianIdentityLink()
    var_data = [
        VariableData.from_vals(df.iloc[:, j].to_numpy(), is_categorical=bool(model.is_categorical_[j]))
        for j in range(df.shape[1])
    ]
    lam_max = compute_lam_max(var_data, y, loss_obj)
    null_model = TrendFilterRegressor(k=k, lam=lam_max * 1.01, loss=family, categorical_features=[1, 2, 3]).fit(df, y)
    np.testing.assert_allclose(null_model.predict_components(df), 0.0, atol=1e-12)


def test_categorical_order_and_relabeling_invariance() -> None:
    """Relabeling or permuting category names yields identical fitted components and predictions."""
    df, y, _, _, _ = make_mixed_data(n=300, seed=7, family="gaussian")

    relabel_map = {"A": "z_label", "B": "a_label", "C": "m_label", "D": "b_label"}
    df_relabeled = df.copy()
    df_relabeled["cat_multi"] = df["cat_multi"].map(relabel_map).astype(str)
    df_relabeled["cat_bin"] = df["cat_bin"].map({0: "no", 1: "yes"})

    m1 = TrendFilterRegressor(k=1, lam=0.02, loss="gaussian", categorical_features=[1, 2, 3]).fit(df, y)
    m2 = TrendFilterRegressor(k=1, lam=0.02, loss="gaussian", categorical_features=[1, 2, 3]).fit(df_relabeled, y)

    np.testing.assert_allclose(m1.intercept_, m2.intercept_, atol=1e-10)
    np.testing.assert_allclose(m1.predict_components(df), m2.predict_components(df_relabeled), atol=1e-10)
    np.testing.assert_allclose(m1.predict(df), m2.predict(df_relabeled), atol=1e-10)


def test_categorical_sample_weight_invariance() -> None:
    """Duplicating rows produces the same fit as passing equivalent sample weights."""
    df, y, _, _, _ = make_mixed_data(n=120, seed=3, family="gaussian")
    rng = np.random.default_rng(11)
    mult = rng.integers(1, 4, size=len(df))

    df_rep = df.iloc[np.repeat(np.arange(len(df)), mult)].reset_index(drop=True)
    y_rep = np.repeat(y, mult)

    m_weighted = TrendFilterRegressor(k=1, lam=0.03, loss="gaussian", categorical_features=[1, 2, 3]).fit(
        df, y, sample_weight=mult.astype(float)
    )
    m_replicated = TrendFilterRegressor(k=1, lam=0.03, loss="gaussian", categorical_features=[1, 2, 3]).fit(
        df_rep, y_rep
    )

    np.testing.assert_allclose(m_weighted.intercept_, m_replicated.intercept_, atol=1e-6)
    np.testing.assert_allclose(m_weighted.predict(df), m_replicated.predict(df), atol=1e-6)


def test_polars_and_inspection_methods() -> None:
    """Polars DataFrames work end-to-end; get_knots and marginal_effects handle categoricals cleanly."""
    df_pd, y, _, _, _ = make_mixed_data(n=250, seed=5, family="gamma")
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

    preds_pl = model.predict(df_pl)
    preds_pd = model.predict(df_pd)
    np.testing.assert_allclose(preds_pl, preds_pd, atol=1e-12)

    knots = model.get_knots()
    assert len(knots) == 4
    assert knots[1].size == 0
    assert knots[2].size == 0
    assert knots[3].size == 0

    effects = model.marginal_effects()
    assert len(effects) == 4
    assert effects[1].feature_name == "cat_multi"
    assert set(effects[1].x.tolist()) == {"A", "B", "C", "D"}
    assert effects[1].component.shape == (4,)
    assert effects[1].response.shape == (4,)
    np.testing.assert_allclose(effects[1].response, np.exp(model.intercept_ + effects[1].component))


def test_all_categorical_dataset() -> None:
    """Estimator fits when every feature is categorical, even with k >= 1 and binary columns."""
    rng = np.random.default_rng(0)
    n = 200
    c0 = rng.choice(["x", "y"], size=n)
    c1 = rng.choice(["p", "q", "r"], size=n)
    X = np.column_stack([c0, c1]).astype(object)
    y = (c0 == "y").astype(float) * 1.5 + (c1 == "r").astype(float) * 2.0 + rng.normal(0, 0.1, size=n)

    model = TrendFilterRegressor(k=2, lam=0.01, loss="gaussian", categorical_features=[0, 1]).fit(X, y)
    preds = model.predict(X)
    assert 1.0 - np.var(preds - y) / np.var(y) > 0.95


def test_cv_with_categorical_features() -> None:
    """TrendFilterRegressorCV supports categorical features with default and custom scorers."""
    df, y, mu, _, _ = make_mixed_data(n=300, seed=9, family="gaussian")

    cv_model = TrendFilterRegressorCV(
        k=1, n_lams=5, cv=3, loss="gaussian", categorical_features=[1, 2, 3], max_iter=100
    ).fit(df, y)
    assert cv_model.lam_ > 0
    np.testing.assert_array_equal(cv_model.is_categorical_, [False, True, True, True])
    assert 1.0 - np.var(cv_model.predict(df) - mu) / np.var(mu) > 0.85

    # Custom sklearn scorer path (exercises shell estimator with mixed-dtype X_val)
    cv_scored = TrendFilterRegressorCV(
        k=1,
        n_lams=4,
        cv=3,
        loss="gaussian",
        scoring="neg_mean_squared_error",
        categorical_features=[1, 2, 3],
        max_iter=100,
    ).fit(df, y)
    assert cv_scored.lam_ > 0
    assert np.all(np.isfinite(cv_scored.cv_scores_))


def test_cv_rare_unseen_category_in_val_fold() -> None:
    """A category appearing only in one CV fold's validation split predicts 0.0 under unknown_categories='zero'."""
    df, y, _, _, _ = make_mixed_data(n=150, seed=12, family="gaussian")
    # Make a rare category appear only in the first 3 rows (fold 0 validation split)
    cat_col = df["cat_multi"].astype(str).to_numpy()
    cat_col[:3] = "RARE"
    df["cat_multi"] = cat_col

    cv_model = TrendFilterRegressorCV(
        k=1, n_lams=4, cv=3, loss="gaussian", categorical_features=[1, 2, 3], unknown_categories="zero"
    ).fit(df, y)
    assert np.all(np.isfinite(cv_model.predict(df)))


def test_categorical_validation_errors() -> None:
    """Invalid categorical_features specs, constant columns, missing values, and unknown categories raise errors."""
    df, y, _, _, _ = make_mixed_data(n=60, seed=0, family="gaussian")

    # Constant categorical column raises ValueError
    df_const = df.copy()
    df_const["cat_bin"] = 1
    with pytest.raises(ValueError, match="requires at least 2"):
        TrendFilterRegressor(k=1, lam=0.1, loss="gaussian", categorical_features=[1, 2, 3]).fit(df_const, y)

    # Constant categorical column in a CV fold raises ValueError
    df_fold_const = df.copy()
    bin_vals = np.zeros(len(df), dtype=int)
    bin_vals[:5] = 1  # Only in fold 0 validation split -> fold 0 training has only 0s
    df_fold_const["cat_bin"] = bin_vals
    with pytest.raises(ValueError, match="in CV fold 0"):
        TrendFilterRegressorCV(k=1, n_lams=3, cv=3, loss="gaussian", categorical_features=[1, 2, 3]).fit(
            df_fold_const, y
        )

    # Invalid categorical_features parameter values
    bad_specs: list[object] = ["from_dtype", ["cat_multi"], [True], [1.5], [-1], [4], [1, 1]]
    for bad_spec in bad_specs:
        with pytest.raises(ValueError):
            TrendFilterRegressor(
                k=1,
                lam=0.1,
                loss="gaussian",
                categorical_features=bad_spec,  # type: ignore[invalid-argument-type]
            ).fit(df, y)

    # Non-numeric column omitted from categorical_features raises ValueError
    with pytest.raises(ValueError, match="could not be converted to float64"):
        TrendFilterRegressor(k=1, lam=0.1, loss="gaussian", categorical_features=[2]).fit(df, y)

    # Missing value in categorical column on fit and predict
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
