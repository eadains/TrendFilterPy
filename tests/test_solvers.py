import warnings

import cvxpy as cp
import numpy as np
import pytest

from trendfilterpy import GammaLogLink, GaussianIdentityLink, TrendFilterRegressor, VariableData
from trendfilterpy.solvers import ADMMWorkspace, admm, compute_lam_max, fused_lasso, gsam, gsam_path, tf_smoother
from trendfilterpy.structs import D1, Dk


def _solve_univariate_tf_cvxpy(z: np.ndarray, var_data: VariableData, k: int, lam: float) -> np.ndarray:
    """Solve weighted univariate k-th order trend filtering directly with CVXPY."""
    n_unique = len(var_data.unique_vals)
    beta = cp.Variable(n_unique)
    D = D1(n_unique) if k == 0 else Dk(var_data.unique_vals, k + 1)
    obj = 0.5 * cp.sum(cp.multiply(var_data.w, cp.square(z - beta[var_data.inv_idxs]))) + lam * cp.norm1(D @ beta)
    prob = cp.Problem(cp.Minimize(obj))
    prob.solve(solver=cp.CLARABEL)
    assert prob.status == cp.OPTIMAL
    beta_val = np.asarray(beta.value, dtype=np.float64)
    return np.asarray(beta_val[var_data.inv_idxs], dtype=np.float64)


def _solve_gsam_gaussian_cvxpy(
    var_data: list[VariableData], y: np.ndarray, k: int, lam: float
) -> tuple[float, np.ndarray]:
    """Solve the Gaussian GSAM convex objective (Eq. 3, Haris et al. 2019) directly with CVXPY."""
    w = var_data[0].w
    w_norm = w / float(np.sum(w))
    sqrt_w = np.sqrt(w_norm)

    beta0 = cp.Variable()
    fs: list[cp.Expression] = []
    penalty: cp.Expression | float = 0.0
    constraints: list[cp.Constraint] = []

    for vd in var_data:
        fu = cp.Variable(len(vd.unique_vals))
        fj = fu[vd.inv_idxs]
        fs.append(fj)
        constraints.append(w_norm @ fj == 0)
        penalty = penalty + lam * cp.norm2(cp.multiply(sqrt_w, fj))
        if not vd.is_categorical:
            D = D1(len(vd.unique_vals)) if k == 0 else Dk(vd.unique_vals, k + 1)
            penalty = penalty + (lam**2) * cp.norm1(D @ fu)

    theta = beta0 + sum(fs)
    obj = 0.5 * cp.sum(cp.multiply(w_norm, cp.square(y - theta))) + penalty
    prob = cp.Problem(cp.Minimize(obj), constraints)
    prob.solve(solver=cp.CLARABEL)
    assert prob.status == cp.OPTIMAL
    assert beta0.value is not None
    components = np.column_stack([np.asarray(f.value, dtype=np.float64) for f in fs])
    return float(np.asarray(beta0.value, dtype=np.float64).item()), components


# ---------------------------------------------------------------------------
# CVXPY exact equivalence suite (Gaussian likelihood)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("weighted", [False, True])
def test_fused_lasso_matches_cvxpy(weighted: bool) -> None:
    """1D fused lasso DP solver matches CVXPY for unweighted, weighted, and heavily regularized inputs."""
    rng = np.random.default_rng(0)
    z = np.sin(np.linspace(0.0, 4.0, 40)) + rng.normal(0.0, 0.25, size=40)
    w = rng.uniform(0.4, 3.0, size=len(z)) if weighted else None
    vd = VariableData.from_vals(np.arange(len(z), dtype=np.float64), w=w)

    # Moderate penalty (nontrivial piecewise constant blocks)
    sol_dp = fused_lasso(z, 0.5, w)
    sol_cp = _solve_univariate_tf_cvxpy(z, vd, k=0, lam=0.5)
    np.testing.assert_allclose(sol_dp, sol_cp, rtol=1e-5, atol=1e-5)

    # Large penalty collapses every coordinate to the (weighted) mean
    sol_const = fused_lasso(z, 1e4, w)
    expected_mean = float(np.average(z, weights=w))
    np.testing.assert_allclose(sol_const, expected_mean, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_admm_matches_cvxpy(k: int) -> None:
    """Specialized ADMM matches CVXPY on non-uniform grids with weights across orders k=1, 2, 3."""
    rng = np.random.default_rng(10 + k)
    x = np.sort(rng.uniform(-2.0, 2.0, size=35))
    y = np.abs(x) + 0.3 * np.sin(2.0 * x) + rng.normal(0.0, 0.1, size=len(x))
    w = rng.uniform(0.5, 3.0, size=len(x))
    vd = VariableData.from_vals(x, w=w)

    sol_cp = _solve_univariate_tf_cvxpy(y, vd, k=k, lam=0.05)

    # Tight tolerances verify exact convergence to the convex optimum
    sol_tight = admm(x, y, k=k, lam=0.05, w=w, max_iter=5000, eps_abs=1e-9, eps_rel=1e-8)
    np.testing.assert_allclose(sol_tight, sol_cp, rtol=1e-5, atol=1e-5)

    # Default tolerances remain close to the optimum
    sol_default = admm(x, y, k=k, lam=0.05, w=w)
    np.testing.assert_allclose(sol_default, sol_cp, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("k", [0, 1, 2])
def test_tf_smoother_with_ties_and_weights_matches_cvxpy(k: int) -> None:
    """tf_smoother matches CVXPY with unsorted inputs, duplicate x values (ties), and non-uniform weights."""
    rng = np.random.default_rng(20 + k)
    knots = np.sort(rng.uniform(-2.0, 2.0, size=18))
    x = rng.choice(knots, size=60)
    y = np.abs(x) + 0.4 * np.cos(x) + rng.normal(0.0, 0.2, size=len(x))
    w = rng.uniform(0.2, 4.0, size=len(x))
    vd = VariableData.from_vals(x, w=w)

    sol_tf = tf_smoother(y, vd, k=k, lam=0.2)
    sol_cp = _solve_univariate_tf_cvxpy(y, vd, k=k, lam=0.2)
    tol = 1e-5 if k == 0 else 1e-3
    np.testing.assert_allclose(sol_tf, sol_cp, rtol=tol, atol=tol)


@pytest.mark.parametrize("k", [0, 1, 2])
def test_gsam_gaussian_matches_cvxpy(k: int) -> None:
    """Gaussian TrendFilterRegressor matches the CVXPY GSAM optimum with ties, noise, categoricals, and weights."""
    rng = np.random.default_rng(30 + k)
    n = 60
    x_tied = rng.choice(np.linspace(-2.0, 2.0, 16), size=n)
    x_smooth = rng.uniform(-2.0, 2.0, size=n)
    x_noise = rng.uniform(-2.0, 2.0, size=n)
    cat = rng.choice(["A", "B", "C"], size=n)
    cat_map = {"A": -0.8, "B": 0.1, "C": 0.7}

    y = (
        1.2
        + np.abs(x_tied)
        + 0.6 * np.sin(2.0 * x_smooth)
        + np.array([cat_map[c] for c in cat])
        + rng.normal(0.0, 0.15, size=n)
    )
    sw = rng.uniform(0.5, 3.0, size=n)
    X = np.column_stack([x_tied, x_smooth, x_noise, cat]).astype(object)

    lam = 0.08
    model = TrendFilterRegressor(
        k=k, lam=lam, loss="gaussian", categorical_features=[3], max_iter=500, tol=1e-7 if k == 0 else 1e-5
    ).fit(X, y, sample_weight=sw)

    var_data = [VariableData.from_vals(X[:, j], w=sw, is_categorical=(j == 3)) for j in range(4)]
    beta_cp, comps_cp = _solve_gsam_gaussian_cvxpy(var_data, y, k=k, lam=lam)

    tol = 1e-4 if k == 0 else 2e-3
    np.testing.assert_allclose(model.intercept_, beta_cp, rtol=tol, atol=tol)
    np.testing.assert_allclose(model.predict_components(X), comps_cp, rtol=tol, atol=tol)
    np.testing.assert_allclose(model.predict(X), beta_cp + comps_cp.sum(axis=1), rtol=tol, atol=tol)
    # Confirm the noise feature is actually zeroed by both solvers under this regularization
    np.testing.assert_allclose(comps_cp[:, 2], 0.0, atol=1e-5)
    np.testing.assert_allclose(model.predict_components(X)[:, 2], 0.0, atol=1e-5)


# ---------------------------------------------------------------------------
# Solver caching, warm starts, lam_max, and conditioning diagnostics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k", [1, 2, 3])
def test_admm_workspace_matches_uncached(k: int) -> None:
    """Precomputed ADMMWorkspace reproduces the uncached ADMM solution identically."""
    rng = np.random.default_rng(40 + k)
    x = np.sort(rng.uniform(-2.0, 2.0, size=40))
    y = np.sin(x) + rng.normal(0.0, 0.1, size=40)
    w = rng.integers(1, 5, size=40).astype(np.float64)

    ws = ADMMWorkspace.from_data(x, k=k, w=w)
    uncached = admm(x, y, k=k, lam=0.05, w=w)
    cached = admm(x, y, k=k, lam=0.05, w=w, workspace=ws)
    np.testing.assert_allclose(cached, uncached, atol=1e-12)


def test_gsam_path_warm_start_equivalence_and_speedup() -> None:
    """Warm-started gsam_path matches cold gsam solutions while using fewer total iterations."""
    rng = np.random.default_rng(50)
    X = rng.uniform(-2.0, 2.0, size=(120, 3))
    mu = np.exp(0.5 + np.abs(X[:, 0]) + 0.5 * np.sin(2.0 * X[:, 1]))
    y = rng.gamma(shape=20.0, scale=mu / 20.0)

    loss = GammaLogLink()
    var_data = [VariableData.from_vals(X[:, j]) for j in range(X.shape[1])]
    lams = np.geomspace(1.0, 0.02, 5)

    warm_results = gsam_path(var_data, y, k=1, lams=lams, loss=loss, max_iter=200, tol=1e-6)
    cold_results = [gsam(var_data, y, k=1, lam=float(lam), loss=loss, max_iter=200, tol=1e-6) for lam in lams]

    assert sum(r[2] for r in warm_results) < sum(r[2] for r in cold_results)
    for (beta_w, comps_w, _, _), (beta_c, comps_c, _, _) in zip(warm_results, cold_results, strict=True):
        eta_w = beta_w + sum(c.fitted_vals for c in comps_w)
        eta_c = beta_c + sum(c.fitted_vals for c in comps_c)
        np.testing.assert_allclose(eta_w, eta_c, rtol=1e-3, atol=1e-3)


def test_compute_lam_max_zeros_all_components() -> None:
    """compute_lam_max produces an intercept-only fit (unweighted and weighted) and handles constant targets."""
    rng = np.random.default_rng(51)
    X = rng.uniform(-2.0, 2.0, size=(120, 3))
    y = 0.5 + np.abs(X[:, 0]) + rng.normal(0.0, 0.2, size=len(X))
    w = rng.uniform(0.2, 4.0, size=len(X))
    loss = GaussianIdentityLink()

    for sw in (None, w):
        var_data = [VariableData.from_vals(X[:, j], w=sw) for j in range(X.shape[1])]
        lam_max = compute_lam_max(var_data, y, loss)
        assert lam_max > 0.0
        model = TrendFilterRegressor(k=1, lam=lam_max, loss="gaussian").fit(X, y, sample_weight=sw)
        np.testing.assert_allclose(model.predict_components(X), 0.0, atol=1e-10)
        np.testing.assert_allclose(model.intercept_, float(np.average(y, weights=sw)), rtol=1e-6)

    # Constant target yields zero null gradient; fallback must remain strictly positive
    var_data_u = [VariableData.from_vals(X[:, j]) for j in range(X.shape[1])]
    assert compute_lam_max(var_data_u, np.ones_like(y), loss) == 1.0


def test_ill_conditioned_admm_warns_once_per_workspace() -> None:
    """Closely spaced x values trigger an ill-conditioning UserWarning at most once per workspace."""
    x = np.linspace(0.0, 1.0, 100)
    h = x[1] - x[0]
    y = np.sin(2.0 * np.pi * x)

    x_bad = x.copy()
    x_bad[50] = x_bad[49] + 1e-7 * h
    ws_bad = ADMMWorkspace.from_data(x_bad, k=1)
    with pytest.warns(UserWarning, match="ill-conditioned"):
        admm(x_bad, y, k=1, lam=0.5, workspace=ws_bad)

    # Well-spaced workspace stays silent; repeated solves on ws_bad do not re-warn
    ws_ok = ADMMWorkspace.from_data(x, k=1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        admm(x, y, k=1, lam=0.5, workspace=ws_ok)
        admm(x_bad, y, k=1, lam=1.0, workspace=ws_bad)
    assert not [w for w in caught if "ill-conditioned" in str(w.message)]

    # End-to-end estimator surfaces the warning
    X = np.column_stack([x_bad, np.linspace(0.0, 1.0, 100)])
    with pytest.warns(UserWarning, match="ill-conditioned"):
        TrendFilterRegressor(k=1, lam=0.05, loss="gaussian", max_iter=20).fit(X, y)
