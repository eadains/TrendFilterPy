import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Self

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numba import jit

from trendfilterpy.losses import LossFunction
from trendfilterpy.structs import Dk, FittedData, UnknownCategoryPolicy, VariableData

# Estimated condition number above which the float64 ADMM linear solve begins losing accuracy
ILL_CONDITIONED_THRESHOLD: float = 1e14


@dataclass
class ADMMWorkspace:
    """Precomputed sparse operators and factorization cache for 1D ADMM trend filtering.

    Holds the scaled difference matrix, Gram matrix, and weight diagonal for a single feature so
    they can be reused across outer GSAM iterations and along a regularization path without
    recomputation.

    Attributes
    ----------
    D : sp.csc_matrix
        Scaled k-th order difference matrix ``diag(dw) @ Dk(x, k)``
    Dt : sp.csc_matrix
        Transpose of ``D`` in CSC format
    DtD : sp.csc_matrix
        Gram matrix ``D.T @ D`` in CSC format
    W : sp.csc_matrix
        Diagonal observation weight matrix in CSC format (normalized by ``w_scale``)
    rho_scale : float
        Grid-spacing factor ``((x[-1] - x[0]) / n) ** k`` from Eq. (19) of Ramdas & Tibshirani (2016)
    w_scale : float
        Mean observation weight used to normalize ``W`` and ``lam`` for constant-scaling invariance
    """

    D: sp.csc_matrix
    Dt: sp.csc_matrix
    DtD: sp.csc_matrix
    W: sp.csc_matrix
    rho_scale: float
    w_scale: float = 1.0
    _factor_cache: dict[float, Callable[[npt.NDArray], npt.NDArray]] = field(default_factory=dict)
    _warned_ill_conditioned: bool = field(default=False, repr=False)

    @classmethod
    def from_data(cls, x: npt.NDArray, k: int, w: npt.NDArray | None = None) -> Self:
        """Construct a workspace for strictly ascending unique knots ``x`` and order ``k``.

        Parameters
        ----------
        x : npt.NDArray
            Strictly ascending unique input knots
        k : int
            Trend filter order, must be >= 1
        w : npt.NDArray | None
            Optional positive weights matching ``x``

        Returns
        -------
        ADMMWorkspace
            Precomputed workspace instance
        """
        n = len(x)
        # To solve for order k we normally want D^(k+1) but the ADMM solver from the paper
        # incorporates the first order difference through the fused lasso solve so we don't want
        # the last D^(1) multiplication from the recursive definition. See Section (4).
        dw = k / (x[k:] - x[: n - k])
        D = (sp.diags(dw) @ Dk(x, k)).tocsc()
        Dt = D.T.tocsc()
        DtD = (Dt @ D).tocsc()
        if w is None:
            w_scale = 1.0
            W = sp.identity(n, format="csc")
        else:
            w_arr = np.asarray(w, dtype=np.float64)
            w_scale = float(np.mean(w_arr))
            W = sp.diags(w_arr / w_scale, format="csc")
        rho_scale = float(((x[-1] - x[0]) / n) ** k)
        return cls(D=D, Dt=Dt, DtD=DtD, W=W, rho_scale=rho_scale, w_scale=w_scale)

    def get_solver(self, rho: float) -> Callable[[npt.NDArray], npt.NDArray]:
        """Return a cached sparse LU solver for ``W + rho * D^T D``.

        Parameters
        ----------
        rho : float
            Augmented Lagrangian penalty parameter

        Returns
        -------
        Callable[[npt.NDArray], npt.NDArray]
            Factorized linear system solver
        """
        solve = self._factor_cache.get(rho)
        if solve is None:
            M = (self.W + rho * self.DtD).tocsc()
            # M is SPD with lambda_min(M) <= 1 (from the constant nullspace of D and unit-mean W),
            # so ||M||_inf is a tight O(n) estimate of cond_2(M).
            if not self._warned_ill_conditioned:
                cond_est = float(spla.norm(M, np.inf))
                if not np.isfinite(cond_est) or cond_est >= ILL_CONDITIONED_THRESHOLD:
                    self._warned_ill_conditioned = True
                    warnings.warn(
                        f"ADMM linear system is ill-conditioned (estimated condition number {cond_est:.2e} >= "
                        f"{ILL_CONDITIONED_THRESHOLD:.0e}), likely due to closely spaced input values. "
                        "Results may be numerically inaccurate; consider rounding or binning near-duplicate "
                        "values, or lowering k.",
                        UserWarning,
                        stacklevel=2,
                    )
            solve = spla.factorized(M)
            self._factor_cache[rho] = solve
        return solve

    def clear_factor_cache(self) -> None:
        """Clear cached LU factorizations when moving to a new lambda value."""
        self._factor_cache.clear()


@jit
def fused_lasso(z: npt.NDArray, t: float, w: npt.NDArray | None = None) -> np.ndarray:
    r"""Solve 1-dimensional fused lasso problem.

    Solves :math:`\min_\beta \frac{1}{2} \lVert z - \beta \rVert_W^2 + t \lVert D^{(1)} \beta \rVert_1`
    where :math:`\lVert v \rVert_W^2 = \sum_i w_i v_i^2`

    See "A Dynamic Programming Algorithm for the Fused Lasso and L0-Segmentation" Johnson (2013)

    Parameters
    ----------
    z : npt.NDArray
        Input data points assumed to be unique and in ascending order (z_1 < ... < z_n)
    t : float
        Regularization parameter. Must be > 0 or solution is trivial.
    w : npt.NDArray | None
        Optional observation weights with matching shape to z. Must be > 0.

    Returns
    -------
    np.ndarray
        Fitted values
    """
    m = len(z)
    # Weights only enter through the slope each data point contributes to a message derivative,
    # so an unweighted solve is the all ones case
    wz = np.ones(m) if w is None else w

    beta = np.empty(m)
    xs = np.empty(2 * m)  # breakpoints (deque, grows both ways)
    a = np.empty(2 * m)  # slope   contributed by each breakpoint
    b = np.empty(2 * m)  # intercept contributed by each breakpoint
    tm = np.empty(m - 1)  # negative back-pointers  t^-_k
    tp = np.empty(m - 1)  # positive back-pointers  t^+_k

    # --- first message, done by hand ---
    tm[0], tp[0] = z[0] - t / wz[0], z[0] + t / wz[0]
    l, r = m - 1, m  # deque bounds
    xs[l], a[l], b[l] = tm[0], wz[0], -wz[0] * z[0] + t
    xs[r], a[r], b[r] = tp[0], -wz[0], wz[0] * z[0] + t
    a_first, b_first = wz[1], -t - wz[1] * z[1]  # leading piece of next derivative
    a_last, b_last = -wz[1], -t + wz[1] * z[1]  # trailing piece

    # --- messages k = 1 ... m-2 ---
    for k in range(1, m - 1):
        # scan up from the left until derivative exceeds -t
        alo, blo = a_first, b_first
        lo = l
        while lo <= r and alo * xs[lo] + blo <= -t:
            alo += a[lo]
            blo += b[lo]
            lo += 1
        tm[k] = (-t - blo) / alo  # negative knot
        l = lo - 1
        xs[l] = tm[k]

        # scan down from the right until derivative falls below +t
        ahi, bhi = a_last, b_last
        hi = r
        while hi >= l and -ahi * xs[hi] - bhi >= t:
            ahi += a[hi]
            bhi += b[hi]
            hi -= 1
        tp[k] = (t + bhi) / (-ahi)  # positive knot
        r = hi + 1
        xs[r] = tp[k]

        # collapse the clipped tails into the two new end pieces
        a[l], b[l] = alo, blo + t
        a[r], b[r] = ahi, bhi + t
        a_first, b_first = wz[k + 1], -t - wz[k + 1] * z[k + 1]
        a_last, b_last = -wz[k + 1], -t + wz[k + 1] * z[k + 1]

    # --- last coordinate: root of the final derivative ---
    alo, blo = a_first, b_first
    lo = l
    while lo <= r and alo * xs[lo] + blo <= 0:
        alo += a[lo]
        blo += b[lo]
        lo += 1
    beta[m - 1] = -blo / alo

    # --- backward pass through the back-pointers (clip and carry) ---
    for k in range(m - 2, -1, -1):
        beta[k] = min(max(beta[k + 1], tm[k]), tp[k])

    return beta


def _admm_solve(
    x: npt.NDArray,
    y: npt.NDArray,
    k: int,
    lam: float,
    w: npt.NDArray | None = None,
    max_iter: int = 200,
    eps_abs: float = 1e-6,
    eps_rel: float = 1e-4,
    workspace: ADMMWorkspace | None = None,
    warm_state: tuple[npt.NDArray, npt.NDArray] | None = None,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """Run ADMM with optional precomputed workspace and primal/dual warm start."""
    n = len(y)
    m = n - k

    ws = ADMMWorkspace.from_data(x, k, w) if workspace is None else workspace
    D = ws.D
    Dt = ws.Dt
    lam_scaled = lam / ws.w_scale
    rho = lam_scaled * ws.rho_scale  # Equation (19)
    solve = ws.get_solver(rho)

    Wy = y if w is None else (w / ws.w_scale) * y

    if warm_state is not None:
        alpha = warm_state[0].copy()
        u = warm_state[1].copy()
    else:
        alpha = np.zeros(m)
        u = np.zeros(m)

    sqrt_m, sqrt_n = np.sqrt(m), np.sqrt(n)
    beta = np.zeros(n)

    for _ in range(max_iter):
        alpha_old = alpha

        # Equation (9) adjusted for presence of weights, weights = identity gives version in paper
        beta = solve(Wy + rho * (Dt @ (alpha + u)))
        Db = D @ beta

        # Equation (12)
        alpha = fused_lasso(Db - u, lam_scaled / rho)

        # Equation (11)
        u = u + (alpha - Db)

        # convergence: Boyd-scaled residuals for A = D~, B = -I, c = 0
        r = alpha - Db  # primal residual
        s = rho * (Dt @ (alpha - alpha_old))  # dual residual
        eps_pri = sqrt_m * eps_abs + eps_rel * max(np.linalg.norm(Db), np.linalg.norm(alpha))
        eps_dual = sqrt_n * eps_abs + eps_rel * rho * np.linalg.norm(Dt @ u)
        if np.linalg.norm(r) <= eps_pri and np.linalg.norm(s) <= eps_dual:
            break

    return beta, (alpha, u)


def admm(
    x: npt.NDArray,
    y: npt.NDArray,
    k: int,
    lam: float,
    w: npt.NDArray | None = None,
    max_iter: int = 200,
    eps_abs: float = 1e-6,
    eps_rel: float = 1e-4,
    workspace: ADMMWorkspace | None = None,
    warm_state: tuple[npt.NDArray, npt.NDArray] | None = None,
) -> np.ndarray:
    """Solve kth order trend filtering problem using ADMM.

    See "Fast and Flexible ADMM Algorithms for Trend Filtering" Ramdas, Tibshirani (2016)

    Parameters
    ----------
    x : npt.NDArray
        Input data assumed to be unique and in ascending order (x_1 < ... < x_n)
    y : npt.NDArray
        Outcome values to be fitted
    k : int
        Order of the trend filter (1 is linear, 2 quadratic, etc) must be >= 1
    lam : float
        Regularization parameter
    w : npt.NDArray | None
        Optional weights
    max_iter : int
        Maximum solver iterations
    eps_abs : float
        Absolute error tolerance for stopping criteria
    eps_rel : float
        Relative error tolerance for stopping criteria
    workspace : ADMMWorkspace | None
        Optional precomputed operator workspace for ``(x, k, w)``
    warm_state : tuple[npt.NDArray, npt.NDArray] | None
        Optional initial ``(alpha, u)`` primal/dual ADMM state

    Returns
    -------
    np.ndarray
        Fitted values
    """
    beta, _ = _admm_solve(
        x=x,
        y=y,
        k=k,
        lam=lam,
        w=w,
        max_iter=max_iter,
        eps_abs=eps_abs,
        eps_rel=eps_rel,
        workspace=workspace,
        warm_state=warm_state,
    )
    return beta


def _tf_smoother_with_state(
    z: npt.NDArray,
    var_data: VariableData,
    k: int,
    lam: float,
    workspace: ADMMWorkspace | None = None,
    warm_state: tuple[npt.NDArray, npt.NDArray] | None = None,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray] | None]:
    """Run 1D trend filtering and return both fitted values and updated ADMM state."""
    # Weighted mean of observed value for each unique value of x
    z_bar = np.bincount(var_data.inv_idxs, weights=var_data.w * z) / var_data.unique_weights
    if var_data.is_categorical:
        # Unordered categorical features have no smoothness penalty; only the outer group-lasso
        # penalty applies after centering.
        return z_bar[var_data.inv_idxs], None
    if k == 0:
        # Order 0 is the fused lasso itself, so the ADMM splitting has nothing to solve for and the
        # DP gives the exact solution directly. Normalize weights and lam by mean unique weight
        # for numerical invariance under constant weight rescaling.
        w_scale = float(np.mean(var_data.unique_weights))
        g = fused_lasso(z_bar, lam / w_scale, var_data.unique_weights / w_scale)
        return g[var_data.inv_idxs], None
    g, new_state = _admm_solve(
        var_data.unique_vals, z_bar, k=k, lam=lam, w=var_data.unique_weights, workspace=workspace, warm_state=warm_state
    )
    return g[var_data.inv_idxs], new_state


def tf_smoother(z: npt.NDArray, var_data: VariableData, k: int, lam: float) -> np.ndarray:
    """Run 1-dimensional trend filtering fitting.

    Parameters
    ----------
    z : npt.NDArray
        Observed values
    var_data : VariableData
        Input data
    k : int
        Trend filter order. Must be >= 0.
    lam : float
        Regularization parameter

    Returns
    -------
    np.ndarray
        Fitted values with identical dimension to z
    """
    fitted, _ = _tf_smoother_with_state(z, var_data, k=k, lam=lam)
    return fitted


def compute_lam_max(var_data: list[VariableData], y: npt.NDArray, loss: LossFunction) -> float:
    r"""Compute a tight upper bound on lambda that shrinks every component to zero.

    Evaluates the loss gradient at the intercept-only (null) model and takes the largest grouped
    empirical L2 norm across features. Because the univariate trend filter smoother is a
    non-expansive contraction, any ``lam >= lam_max`` yields an intercept-only fit.

    Parameters
    ----------
    var_data : list[VariableData]
        Input data for each feature
    y : npt.NDArray
        Outcome values
    loss : LossFunction
        Loss function providing the likelihood

    Returns
    -------
    float
        Strictly positive upper bound on ``lam`` (falls back to 1.0 for degenerate constant targets)

    Notes
    -----
    Starting from the intercept-only (null) model :math:`F = 0`, :math:`\beta = \beta_0^*` with
    null gradient :math:`r_0 = \nabla_\theta (-\ell)(y, \beta_0^* \mathbf{1})`, one GSAM proximal
    step on feature :math:`j` computes :math:`f_j^{\text{inter}} = \text{tf\_smoother}(-t r_0) -
    \text{mean}(\cdot)` and thresholds the component to zero whenever
    :math:`\|f_j^{\text{inter}}\|_n \le t \lambda`.

    Inside ``tf_smoother``, tied values of :math:`x_j` are first averaged into weighted means
    :math:`\bar{r}_{0,j}` with multiplicity weights :math:`w_j = \text{counts}_j`. Because the
    trend filtering proximal operator is a non-expansive contraction under :math:`\|\cdot\|_{W_j}`
    and centering cannot increase the :math:`L_2` norm,

    .. math::
        \|f_j^{\text{inter}}\|_n \le t \|\bar{r}_{0,j}\|_n
        = t \sqrt{\frac{1}{n} \sum_u w_{j,u} \bar{r}_{0,j,u}^2}.

    Setting :math:`\lambda_{\max} = \max_j \|\bar{r}_{0,j}\|_n` therefore guarantees that every
    component is shrunk to zero for all :math:`\lambda \ge \lambda_{\max}` in :math:`O(np)` time
    without invoking ADMM.
    """
    n = len(y)
    w = var_data[0].w
    w_tot = float(np.sum(w))
    beta0 = loss.null_intercept(y, sample_weight=w)
    r0 = loss.grad(y, np.full(n, beta0, dtype=np.float64))

    lam_max = 0.0
    for vd in var_data:
        r0_bar = np.bincount(vd.inv_idxs, weights=vd.w * r0) / vd.unique_weights
        norm_n = float(np.sqrt(np.sum(vd.unique_weights * r0_bar**2) / w_tot))
        lam_max = max(lam_max, norm_n)

    return lam_max if lam_max > 0.0 and np.isfinite(lam_max) else 1.0


def _gsam_solve(
    var_data: list[VariableData],
    y: npt.NDArray,
    k: int,
    lam: float,
    loss: LossFunction,
    max_iter: int = 200,
    tol: float = 1e-6,
    t0: float = 1.0,
    workspaces: list[ADMMWorkspace | None] | None = None,
    beta_init: float | None = None,
    F_init: npt.NDArray | None = None,
    admm_states_init: list[tuple[np.ndarray, np.ndarray] | None] | None = None,
) -> tuple[float, np.ndarray, list[tuple[np.ndarray, np.ndarray] | None], int, bool]:
    """Run block proximal gradient GSAM with optional workspaces and warm-start state."""
    n = len(var_data[0].x)
    p = len(var_data)
    w = var_data[0].w
    w_tot = float(np.sum(w))
    w_norm = w / w_tot

    if workspaces is None:
        workspaces = [
            ADMMWorkspace.from_data(vd.unique_vals, k, vd.unique_weights) if (k > 0 and not vd.is_categorical) else None
            for vd in var_data
        ]

    F = np.zeros((n, p)) if F_init is None else np.array(F_init, dtype=np.float64, copy=True)
    beta = 0.0 if beta_init is None else float(beta_init)
    admm_states: list[tuple[np.ndarray, np.ndarray] | None] = (
        [None] * p if admm_states_init is None else list(admm_states_init)
    )
    n_iter = max_iter
    converged = False

    for i in range(max_iter):
        # Step (3)
        theta = beta + F.sum(axis=1)
        r = loss.grad(y, theta)
        g_curr = loss.neg_loglik(y, theta, sample_weight=w)

        t = t0
        trial_states: list[tuple[np.ndarray, np.ndarray] | None] = [None] * p
        while True:
            F_new = np.empty_like(F)
            # Step (4) (incorrectly denoted as the sum in the paper instead of the mean)
            beta_new = beta - t * float(np.dot(w_norm, r))
            for j in range(p):
                # Step (6)
                f_inter, trial_states[j] = _tf_smoother_with_state(
                    F[:, j] - t * r,
                    var_data[j],
                    k=k,
                    lam=w_tot * t * lam**2,
                    workspace=workspaces[j],
                    warm_state=admm_states[j],
                )
                f_inter -= float(np.dot(w_norm, f_inter))  # Weighted sum-to-zero constraint for identifiability
                # Step (7)
                norm_n = float(np.sqrt(np.dot(w_norm, f_inter**2)))
                scale = max(0.0, 1.0 - t * lam / norm_n) if norm_n > 0.0 else 0.0
                F_new[:, j] = scale * f_inter

            theta_new = beta_new + F_new.sum(axis=1)
            with np.errstate(over="ignore", invalid="ignore"):
                g_new = loss.neg_loglik(y, theta_new, sample_weight=w)
            dtheta = theta_new - theta

            # Evaluate line search
            # Surrogate based on equations (9) and (10), this checks if the current step size satisfies
            # the majorizing inequality
            dF = F_new - F
            dF_sq_w = np.dot(w_norm, dF**2)
            param_diff_sq = (beta_new - beta) ** 2 + float(np.sum(dF_sq_w))
            surrogate = g_curr + float(np.dot(w_norm, r * dtheta)) + (1.0 / (2 * t)) * param_diff_sq
            if (np.isfinite(g_new) and g_new <= surrogate + 1e-12) or t < 1e-10:
                break
            t *= 0.5

        admm_states = trial_states
        change = float(np.sqrt(np.mean(dF_sq_w) + (beta_new - beta) ** 2))
        F, beta = F_new, beta_new
        if change < tol:
            n_iter, converged = i + 1, True
            break

    return float(beta), F, admm_states, n_iter, converged


def gsam(
    var_data: list[VariableData],
    y: npt.NDArray,
    k: int,
    lam: float,
    loss: LossFunction,
    max_iter: int = 200,
    tol: float = 1e-6,
    t0: float = 1.0,
    beta_init: float | None = None,
    F_init: npt.NDArray | None = None,
    unknown_categories: UnknownCategoryPolicy = "zero",
) -> tuple[float, list[FittedData], int, bool]:
    r"""Run general fitting algorithm for additive trend filtering models with given likelihood.

    See "Generalized Sparse Additive Models" Haris, Simon, Shojaie (2019)

    Parameters
    ----------
    var_data : list[VariableData]
        Input data for each of the input variables
    y : npt.NDArray
        Outcome values to be fitted
    k : int
        Order of the trend filter (0 is piecewise constant, 1 is linear, 2 quadratic, etc). Must be >= 0.
    lam : float
        Regularization parameter
    loss : LossFunction
        Loss function providing the likelihood under which the model is fit
    max_iter : int
        Maximum number of iterations
    tol : float
        Convergence tolerance
    t0 : float
        Initial step size for the line search
    beta_init : float | None
        Optional initial intercept for warm starting
    F_init : npt.NDArray | None
        Optional initial fitted component matrix of shape (n_samples, n_features) for warm starting

    Returns
    -------
    beta : float
        Fitted intercept term
    fitted_data : list[FittedData]
        Fitted component for each of the variable data inputs
    n_iter : int
        Number of iterations that were run
    converged : bool
        Whether the iterations stopped because the convergence tolerance was met
    """
    beta, F, _, n_iter, converged = _gsam_solve(
        var_data=var_data,
        y=y,
        k=k,
        lam=lam,
        loss=loss,
        max_iter=max_iter,
        tol=tol,
        t0=t0,
        beta_init=beta_init,
        F_init=F_init,
    )
    fitted_data = [
        FittedData.from_vals(var_data=data, fitted_vals=F[:, j], k=k, unknown_categories=unknown_categories)
        for j, data in enumerate(var_data)
    ]
    return beta, fitted_data, n_iter, converged


def gsam_path(
    var_data: list[VariableData],
    y: npt.NDArray,
    k: int,
    lams: npt.ArrayLike,
    loss: LossFunction,
    max_iter: int = 200,
    tol: float = 1e-6,
    t0: float = 1.0,
    unknown_categories: UnknownCategoryPolicy = "zero",
) -> list[tuple[float, list[FittedData], int, bool]]:
    """Fit a sequence of GSAM models along a regularization path with warm starts.

    Reuses per-feature ADMM operator workspaces across the entire path and warm-starts both the
    outer GSAM iterates ``(beta, F)`` and inner ADMM primal/dual variables ``(alpha, u)`` from one
    regularization level to the next. Pass ``lams`` in descending order (sparsest to most flexible)
    for best convergence speed.

    Parameters
    ----------
    var_data : list[VariableData]
        Input data for each of the input variables
    y : npt.NDArray
        Outcome values to be fitted
    k : int
        Order of the trend filter. Must be >= 0.
    lams : npt.ArrayLike
        1D sequence of positive regularization parameters
    loss : LossFunction
        Loss function providing the likelihood under which the models are fit
    max_iter : int
        Maximum number of outer GSAM iterations per ``lam`` value
    tol : float
        Convergence tolerance
    t0 : float
        Initial step size for each iteration's line search

    Returns
    -------
    list[tuple[float, list[FittedData], int, bool]]
        List of ``(beta, fitted_data, n_iter, converged)`` tuples aligned with ``lams``
    """
    lams_arr = np.asarray(lams, dtype=np.float64)
    n = len(var_data[0].x)
    p = len(var_data)

    workspaces: list[ADMMWorkspace | None] = [
        ADMMWorkspace.from_data(vd.unique_vals, k, vd.unique_weights) if (k > 0 and not vd.is_categorical) else None
        for vd in var_data
    ]

    beta: float = loss.null_intercept(y, sample_weight=var_data[0].w)
    F = np.zeros((n, p), dtype=np.float64)
    admm_states: list[tuple[np.ndarray, np.ndarray] | None] = [None] * p

    results: list[tuple[float, list[FittedData], int, bool]] = []
    for lam in lams_arr:
        for ws in workspaces:
            if ws is not None:
                ws.clear_factor_cache()
        beta, F, admm_states, n_iter, converged = _gsam_solve(
            var_data=var_data,
            y=y,
            k=k,
            lam=float(lam),
            loss=loss,
            max_iter=max_iter,
            tol=tol,
            t0=t0,
            workspaces=workspaces,
            beta_init=beta,
            F_init=F,
            admm_states_init=admm_states,
        )
        fitted_data = [
            FittedData.from_vals(var_data=data, fitted_vals=F[:, j], k=k, unknown_categories=unknown_categories)
            for j, data in enumerate(var_data)
        ]
        results.append((beta, fitted_data, n_iter, converged))

    return results
