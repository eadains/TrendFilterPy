from dataclasses import dataclass, field
from math import factorial
from typing import Literal, Self

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

UnknownCategoryPolicy = Literal["zero", "error"]


def _is_missing_value(val: object) -> bool:
    """Return True if ``val`` represents a missing value (``None``, ``NaN``, or ``pd.NA``)."""
    if val is None:
        return True
    if isinstance(val, (float, np.floating)):
        return bool(np.isnan(val))
    # Handle pandas.NA / polars null-like sentinels without importing pandas or polars
    return type(val).__name__ == "NAType"


def _to_python_key(val: object) -> object:
    """Convert NumPy scalar keys to plain Python objects for fast dictionary lookup."""
    return val.item() if isinstance(val, np.generic) else val


def _extract_unique_categorical(x_arr: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray]:
    """Extract unique category values, first indices, inverse indices, and counts."""
    try:
        unique_vals, unique_idxs, inv_idxs, counts = np.unique(
            x_arr, return_index=True, return_inverse=True, return_counts=True
        )
        return unique_vals, unique_idxs, inv_idxs, counts
    except TypeError:
        # Mixed-type object arrays cannot be sorted by np.unique; preserve first-seen order
        seen: dict[object, int] = {}
        unique_list: list[object] = []
        unique_idxs_list: list[int] = []
        counts_list: list[int] = []
        inv_idxs = np.empty(len(x_arr), dtype=np.intp)
        for idx, raw_val in enumerate(x_arr):
            key = _to_python_key(raw_val)
            code = seen.get(key)
            if code is None:
                code = len(unique_list)
                seen[key] = code
                unique_list.append(key)
                unique_idxs_list.append(idx)
                counts_list.append(1)
            else:
                counts_list[code] += 1
            inv_idxs[idx] = code
        unique_vals = np.empty(len(unique_list), dtype=object)
        unique_vals[:] = unique_list
        return (
            unique_vals,
            np.asarray(unique_idxs_list, dtype=np.intp),
            inv_idxs,
            np.asarray(counts_list, dtype=np.intp),
        )


@dataclass
class VariableData:
    """Dataclass for data corresponding to a single input variable.

    Attributes
    ----------
    x : npt.NDArray
        1-dimensional input data array
    w : npt.NDArray
        1-dimensional weight array having matching shape to x
    unique_vals : npt.NDArray
        Array containing all unique values from x
    unique_idxs : npt.NDArray
        Array of indicies that pick out the unique values from x.
        Has length equal to unique_vals
    counts : npt.NDArray
        Array containing counts of how many times each unique value appears in x
        Has length equal to unique_vals
    inv_idxs : npt.NDArray
        Array containing indices that will reconstruct x from the array of unique values.
        Has length equal to x.
    unique_weights : npt.NDArray
        Array containing the summed observation weight for each unique value in x.
        Has length equal to unique_vals.
    is_categorical : bool, default=False
        Whether this variable represents an unordered categorical feature rather than a
        continuous numeric feature.
    """

    x: npt.NDArray
    w: npt.NDArray
    unique_vals: npt.NDArray
    unique_idxs: npt.NDArray
    counts: npt.NDArray
    inv_idxs: npt.NDArray
    unique_weights: npt.NDArray
    is_categorical: bool = False

    def __post_init__(self) -> None:
        """Validate dimensionality and weight invariants."""
        if self.x.ndim != 1:
            raise ValueError(f"x must be 1-dimensional, got shape {self.x.shape}.")
        if self.w.shape != self.x.shape:
            raise ValueError(f"w must match shape of x ({self.x.shape}), got {self.w.shape}.")
        if not np.all(np.isfinite(self.w)) or np.any(self.w < 0):
            raise ValueError("w must contain finite non-negative values.")
        if np.any(self.unique_weights <= 0):
            raise ValueError("Every unique value in x must have strictly positive total weight.")

    @classmethod
    def from_vals(cls, x: npt.NDArray, w: npt.NDArray | None = None, is_categorical: bool = False) -> Self:
        """Construct class instance from array of input values and weights.

        Parameters
        ----------
        x : npt.NDArray
            1-dimensional input array
        w : npt.NDArray | None
            Optional 1-dimensional non-negative weight array with shape matching x
        is_categorical : bool, default=False
            If ``True``, treat ``x`` as an unordered categorical variable preserving category
            labels instead of coercing to ``float64``.

        Returns
        -------
        VariableData
            Instantiated VariableData object
        """
        if is_categorical:
            x_arr = np.asarray(x)
            if x_arr.ndim != 1:
                raise ValueError(f"x must be 1-dimensional, got shape {x_arr.shape}.")
            if np.issubdtype(x_arr.dtype, np.floating):
                if np.any(np.isnan(x_arr)):
                    raise ValueError("Categorical feature values must not contain missing (NaN) values.")
            elif x_arr.dtype == object and any(_is_missing_value(v) for v in x_arr):
                raise ValueError("Categorical feature values must not contain missing (None/NaN) values.")
        else:
            x_arr = np.asarray(x, dtype=np.float64)
            if x_arr.ndim != 1:
                raise ValueError(f"x must be 1-dimensional, got shape {x_arr.shape}.")

        w_arr = np.ones(len(x_arr), dtype=np.float64) if w is None else np.asarray(w, dtype=np.float64)
        if w_arr.shape != x_arr.shape:
            raise ValueError(f"w must match shape of x ({x_arr.shape}), got {w_arr.shape}.")

        if is_categorical:
            unique_vals, unique_idxs, inv_idxs, counts = _extract_unique_categorical(x_arr)
        else:
            unique_vals, unique_idxs, inv_idxs, counts = np.unique(
                x_arr, return_index=True, return_inverse=True, return_counts=True
            )
        unique_weights = np.bincount(inv_idxs, weights=w_arr).astype(np.float64)

        return cls(
            x=x_arr,
            w=w_arr,
            unique_vals=unique_vals,
            unique_idxs=unique_idxs,
            counts=counts,
            inv_idxs=inv_idxs,
            unique_weights=unique_weights,
            is_categorical=is_categorical,
        )


def D1(n: int) -> sp.csc_matrix:
    """Generate (n-1) x n first difference matrix.

    Equation (5) in "Additive Models with Trend Filtering" Sadhanala, Tibshirani (2019)

    Parameters
    ----------
    n : int
        Dimension

    Returns
    -------
    scipy.sparse.csc_matrix
        Sparse difference matrix
    """
    ones = np.ones(n)
    return sp.spdiags([-ones, ones], range(2), m=n - 1, n=n, format="csc")  # type: ignore


def Dk(x: npt.NDArray, k: int) -> sp.csc_matrix:
    """Recrusively generate kth order difference matrix.

    Equation (6) in "Additive Models with Trend Filtering" Sadhanala, Tibshirani (2019)

    Has dimension (n - k - 1) x n

    Parameters
    ----------
    x : npt.NDArray
        1-dimensional input data points assumed to be unique and in ascending order (x_1 < ... < x_n)
    k : int
        Difference matrix order. Must be >= 1

    Returns
    -------
    scipy.sparse.csc_matrix
        Sparse difference matrix
    """
    n = len(x)
    D = sp.identity(n, format="csc")
    for j in range(1, k + 1):
        m = n - j + 1
        w = (j - 1) / (x[j - 1 :] - x[: n - j + 1]) if j > 1 else np.ones(m)
        D = D1(m) @ sp.diags(w) @ D
    return D  # type: ignore


def compute_falling_factorial_coefficients(var_data: VariableData, fitted_vals: npt.NDArray, k: int) -> npt.NDArray:
    """Compute the falling factorial basis coefficients for a fitted component.

    See equations (14) and (15) in "Additive Models with Trend Filtering" Sadhanala, Tibshirani (2019).
    The first k + 1 entries are the polynomial coefficients a_j and the remaining entries are the
    knot-producing coefficients b_j, which are zero wherever the fit has no knot.

    Parameters
    ----------
    var_data : VariableData
        Data for the input variable the component was fit against
    fitted_vals : npt.NDArray
        1-dimensional array of fitted component values with matching shape to var_data.x
    k : int
        Order of the trend filter

    Returns
    -------
    npt.NDArray
        1-dimensional array of coefficients of length len(var_data.unique_vals), holding the
        k + 1 polynomial coefficients followed by the knot-producing coefficients
    """
    # Equation (14): Compute polynomial coefficients a_j (size: k + 1)
    a_j = np.zeros(k + 1)
    a_j[0] = fitted_vals[var_data.unique_idxs][0]  #
    # # Equation (15): Compute knot-producing coefficients b_j (size: n - k - 1)
    D_k1 = Dk(var_data.unique_vals, k + 1)
    b_j = (1.0 / factorial(k)) * (D_k1 @ fitted_vals[var_data.unique_idxs])

    for l in range(2, k + 2):
        D_l_minus_1 = Dk(var_data.unique_vals, l - 1)
        D_theta = D_l_minus_1 @ fitted_vals[var_data.unique_idxs]

        # We only need the first element of the diagonal matrix. This is the weight from the recursive
        # definition of D^(x, l): (l - 1) / (x_{i + l - 1} - x_i), evaluated at the first row.
        first_diag_val = (l - 1) / (var_data.unique_vals[l - 1] - var_data.unique_vals[0])

        # Eq (14): (a_j)_l = (1 / (l - 1)!) * [diag(...) * D * theta]_1
        a_j[l - 1] = (1.0 / factorial(l - 1)) * first_diag_val * D_theta[0]

    # Combine a_j and b_j into a single array of size n
    return np.concatenate([a_j, b_j])


def evaluate_falling_factorial(x: npt.NDArray | float, knots: npt.NDArray, k: int, l: npt.NDArray | int) -> npt.NDArray:
    """Evaluate the l-th falling factorial basis function at each point of x.

    Equation (8) in "Additive Models with Trend Filtering" Sadhanala, Tibshirani (2019)

    Note: 'l' here is 1-indexed (runs from 1 to n) to map the paper's math.

    Parameters
    ----------
    x : npt.NDArray | float
        Points to evaluate at. A scalar is treated as a length 1 array.
    knots : npt.NDArray
        1-dimensional array of training points assumed to be unique and in ascending order,
        which supply the knots of the basis
    k : int
        Order of the trend filter
    l : npt.NDArray | int
        1-indexed basis function index, or array of such indices, each running from 1 to
        len(knots)

    Returns
    -------
    npt.NDArray
        For scalar l, a 1-dimensional array of length len(x) holding h_l evaluated at every
        point of x. For array l, a basis matrix of shape (len(x), len(l)) whose column q holds
        h_{l_q} evaluated at every point of x.
    """
    x = np.atleast_1d(np.asarray(x, dtype=float))
    l_arr = np.atleast_1d(np.asarray(l))

    H = np.empty((x.size, l_arr.size))
    is_poly = l_arr <= k + 1

    # Polynomial terms (l <= k + 1)
    # prod over m = 1 to l - 1 of (x - knots[m - 1]), empty product is 1. Over l these are the
    # running products of the first k knot differences, so one cumprod holds every column
    if is_poly.any():
        h_poly = np.empty((x.size, k + 1))
        h_poly[:, 0] = 1.0
        if k > 0:
            np.cumprod(x[:, None] - knots[None, :k], axis=1, out=h_poly[:, 1:])
        H[:, is_poly] = h_poly[:, l_arr[is_poly] - 1]

    # Knot-producing terms (i = l - k - 1)
    # Over l these are sliding products of width k, built one knot offset at a time so the loop
    # runs k times rather than once per l
    if not is_poly.all():
        i = l_arr[~is_poly] - k - 1
        h_knot = np.ones((x.size, i.size))
        # prod over m = 1 to k of (x - knots[i + m - 1])
        for m in range(k):
            h_knot *= x[:, None] - knots[None, i + m]
        # Indicator 1{x > X_j^{(i+k)}}
        h_knot *= x[:, None] > knots[None, i + k - 1]
        H[:, ~is_poly] = h_knot

    return H[:, 0] if np.ndim(l) == 0 else H


@dataclass
class FittedData:
    """Dataclass for the fitted component corresponding to a single input variable.

    Attributes
    ----------
    k : int
        Order of the trend filter
    var_data : VariableData
        Data for the input variable the component was fit against
    fitted_vals : npt.NDArray
        1-dimensional array of fitted component values with matching shape to var_data.x
    alphas : npt.NDArray
        Falling factorial basis coefficients for numeric components, or per-category fitted
        effects aligned with ``var_data.unique_vals`` for categorical components.
        Has length equal to ``var_data.unique_vals``.
    unknown_categories : {"zero", "error"}, default="zero"
        Policy for handling unseen categories during ``predict`` when ``var_data.is_categorical``
        is ``True``. ``"zero"`` evaluates unseen categories to ``0.0`` (the centered baseline);
        ``"error"`` raises a ``ValueError``.
    """

    k: int
    var_data: VariableData
    fitted_vals: npt.NDArray
    alphas: npt.NDArray
    unknown_categories: UnknownCategoryPolicy = "zero"
    _category_map: dict[object, float] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        """Build category lookup table for categorical components."""
        if self.var_data.is_categorical and not self._category_map:
            self._category_map = {
                _to_python_key(val): float(eff) for val, eff in zip(self.var_data.unique_vals, self.alphas, strict=True)
            }

    @classmethod
    def from_vals(
        cls,
        k: int,
        var_data: VariableData,
        fitted_vals: npt.NDArray,
        unknown_categories: UnknownCategoryPolicy = "zero",
    ) -> Self:
        """Construct class instance from fitted component values, computing their basis coefficients.

        Parameters
        ----------
        k : int
            Order of the trend filter (0 is piecewise constant, 1 is linear, 2 quadratic, etc). Must be >= 0.
        var_data : VariableData
            Data for the input variable the component was fit against
        fitted_vals : npt.NDArray
            1-dimensional array of fitted component values with matching shape to var_data.x
        unknown_categories : {"zero", "error"}, default="zero"
            Policy for unseen categories at prediction time (only used for categorical components).

        Returns
        -------
        FittedData
            Instantiated FittedData object
        """
        if var_data.is_categorical:
            alphas = np.asarray(fitted_vals[var_data.unique_idxs], dtype=np.float64)
        else:
            alphas = compute_falling_factorial_coefficients(var_data=var_data, fitted_vals=fitted_vals, k=k)
        return cls(
            k=k, var_data=var_data, fitted_vals=fitted_vals, alphas=alphas, unknown_categories=unknown_categories
        )

    def predict(self, x: npt.NDArray) -> npt.NDArray:
        """Evaluate the fitted component at each point of x.

        See Appendix A.1 in "Additive Models with Trend Filtering" Sadhanala, Tibshirani (2019)

        Parameters
        ----------
        x : npt.NDArray
            1-dimensional array of points to evaluate at

        Returns
        -------
        npt.NDArray
            Array of predictions with matching shape to x
        """
        if self.var_data.is_categorical:
            x_arr = np.atleast_1d(np.asarray(x))
            if self.unknown_categories == "zero":
                return np.fromiter(
                    (self._category_map.get(_to_python_key(v), 0.0) for v in x_arr), dtype=np.float64, count=len(x_arr)
                )
            preds = np.empty(len(x_arr), dtype=np.float64)
            for idx, raw_val in enumerate(x_arr):
                key = _to_python_key(raw_val)
                if key not in self._category_map:
                    raise ValueError(f"Found unknown category {key!r} during prediction.")
                preds[idx] = self._category_map[key]
            return preds

        # Only evaluate terms whose alpha is nonzero, this removes operations when regularization is high
        # and there are limited knot points
        l = np.flatnonzero(self.alphas) + 1  # 1-indexed to match the paper's math

        # Eq (13): the dot product of thecoefficients with the basis matrix whose columns are the h_l
        H = evaluate_falling_factorial(x, self.var_data.unique_vals, self.k, l)
        return np.dot(H, self.alphas[l - 1])
