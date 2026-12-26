import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
from numba import jit

from trendfilterpy.losses import LossFunction
from trendfilterpy.structs import Dk, FittedData, VariableData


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


def admm(
    x: npt.NDArray,
    y: npt.NDArray,
    k: int,
    lam: float,
    w: npt.NDArray | None = None,
    max_iter: int = 200,
    eps_abs: float = 1e-6,
    eps_rel: float = 1e-4,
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
    max_iter : n
        Maximum solver iterations
    eps_abs : float
        Absolute error tolerance for stopping criteria
    eps_rel : float
        Relative error tolerance for stopping criteria

    Returns
    -------
    np.ndarray
        Fitted values
    """
    n = len(y)
    D = Dk(x, k)
    m = n - k

    # To solve for order k we normally want D^(k+1) but the ADMM solver from the paper incorporates the first
    # order difference through the fused lasso solve so we don't want the last D^(1) multiplication from the recursive
    # definition. So, we generate the kth difference matrix and then multiply the approriate weights.
    # See section (4)
    dw = k / (x[k:] - x[: n - k])
    D = sp.diags(dw) @ D

    rho = lam * ((x[-1] - x[0]) / n) ** k  # Equation (19)
    # factor (W + rho * D^T D) once for repeated solving below
    W = sp.identity(n, format="csc") if w is None else sp.diags(w)
    M = (W + rho * (D.T @ D)).tocsc()
    solve = sp.linalg.factorized(M)  # type: ignore

    Wy = y if w is None else w * y

    alpha, u = (np.zeros(m), np.zeros(m))
    sqrt_m, sqrt_n = np.sqrt(m), np.sqrt(n)

    for _ in range(max_iter):
        alpha_old = alpha

        # Equation (9) adjusted for presence of weights, weights = identity gives version in paper
        beta = solve(Wy + rho * (D.T @ (alpha + u)))
        Db = D @ beta

        # Equation (12)
        alpha = fused_lasso(Db - u, lam / rho)

        # Equation (11)
        u = u + (alpha - Db)

        # convergence: Boyd-scaled residuals for A = D~, B = -I, c = 0
        r = alpha - Db  # primal residual
        s = rho * (D.T @ (alpha - alpha_old))  # dual residual
        eps_pri = sqrt_m * eps_abs + eps_rel * max(np.linalg.norm(Db), np.linalg.norm(alpha))
        eps_dual = sqrt_n * eps_abs + eps_rel * rho * np.linalg.norm(D.T @ u)
        if np.linalg.norm(r) <= eps_pri and np.linalg.norm(s) <= eps_dual:
            break

    return beta  # type: ignore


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
    # Mean of observed value for each unique value of x
    z_bar = np.bincount(var_data.inv_idxs, weights=z) / var_data.counts
    if k == 0:
        # Order 0 is the fused lasso itself, so the ADMM splitting has nothing to solve for and the
        # DP gives the exact solution directly
        g = fused_lasso(z_bar, lam, var_data.counts.astype(np.float64))
    else:
        g = admm(var_data.unique_vals, z_bar, k=k, lam=lam, w=var_data.counts)
    return g[var_data.inv_idxs]


def gsam(
    var_data: list[VariableData],
    y: npt.NDArray,
    k: int,
    lam: float,
    loss: LossFunction,
    max_iter: int = 200,
    tol: float = 1e-6,
    t0: float = 1.0,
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
    n = len(var_data[0].x)
    p = len(var_data)

    F = np.zeros((n, p))
    beta = 0.0
    n_iter = max_iter
    converged = False

    for i in range(max_iter):
        # Step (3)
        theta = beta + F.sum(axis=1)
        r = loss.grad(y, theta)

        t = t0
        while True:
            F_new = np.empty_like(F)
            # Step (4) (incorrectly denoted as the sum in the paper instead of the mean)
            beta_new = beta - t * np.mean(r)
            for j in range(p):
                # Step (6)
                f_inter = tf_smoother(F[:, j] - t * r, var_data[j], k=k, lam=n * t * lam**2)
                f_inter -= np.mean(f_inter)  # Sum to zero constraint for identifiability
                # Step (7)
                F_new[:, j] = np.maximum(0.0, 1 - t * lam / (np.linalg.norm(f_inter, ord=2) / np.sqrt(n))) * f_inter

            theta_new = beta_new + F_new.sum(axis=1)
            g_new = loss.neg_loglik(y, theta_new)
            dtheta = theta_new - theta

            # Evaluate line search
            # Surrogate based on equations (9) and (10), this checks if the current step size satifies
            # the majorizing inequality
            param_diff_sq = (beta_new - beta) ** 2 + np.sum(np.mean((F_new - F) ** 2, axis=0))
            surrogate = loss.neg_loglik(y, theta) + np.mean(r * dtheta) + (1.0 / (2 * t)) * param_diff_sq
            if g_new <= surrogate + 1e-12 or t < 1e-10:
                break
            t *= 0.5

        change = np.sqrt(np.mean((F_new - F) ** 2) + (beta_new - beta) ** 2)
        F, beta = F_new, beta_new
        if change < tol:
            n_iter, converged = i + 1, True
            break

    fitted_data = [FittedData.from_vals(var_data=data, fitted_vals=F[:, j], k=k) for j, data in enumerate(var_data)]
    return float(beta), fitted_data, n_iter, converged
