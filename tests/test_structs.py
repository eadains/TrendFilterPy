from math import factorial

import numpy as np
import pytest

from trendfilterpy import FittedData, VariableData
from trendfilterpy.structs import D1, Dk, compute_falling_factorial_coefficients, evaluate_falling_factorial


def test_difference_matrices_and_polynomial_nullspace() -> None:
    """D1 and Dk have expected shapes, annihilate lower-degree polynomials, and match divided-difference scaling."""
    D_first = D1(5).toarray()
    expected = np.array(
        [[-1.0, 1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 1.0, 0.0], [0.0, 0.0, 0.0, -1.0, 1.0]]
    )
    np.testing.assert_array_equal(D_first, expected)

    x = np.array([-2.0, -1.3, -0.4, 0.1, 0.9, 1.5, 2.7, 3.0])
    for k in (1, 2, 3):
        D = Dk(x, k)
        assert D.shape == (len(x) - k, len(x))
        for deg in range(k):
            np.testing.assert_allclose(D @ (x**deg), 0.0, atol=1e-12)
        np.testing.assert_allclose(D @ (x**k), factorial(k - 1) * (x[k:] - x[:-k]), rtol=1e-12, atol=1e-12)


def test_variable_data_numeric_ties_weights_and_validation() -> None:
    """Numeric VariableData deduplicates, sorts, sums weights by unique value, and validates invariants."""
    x = np.array([2.0, 0.5, 2.0, -1.0, 0.5])
    w = np.array([1.0, 2.5, 3.0, 0.5, 1.5])
    vd = VariableData.from_vals(x, w=w)

    assert not vd.is_categorical
    np.testing.assert_array_equal(vd.unique_vals, [-1.0, 0.5, 2.0])
    np.testing.assert_array_equal(vd.counts, [1, 2, 2])
    np.testing.assert_allclose(vd.unique_weights, [0.5, 4.0, 4.0])
    np.testing.assert_array_equal(vd.unique_vals[vd.inv_idxs], x)
    np.testing.assert_array_equal(vd.x[vd.unique_idxs], vd.unique_vals)

    with pytest.raises(ValueError, match="1-dimensional"):
        VariableData.from_vals(np.ones((3, 2)))
    with pytest.raises(ValueError, match="match shape"):
        VariableData.from_vals(x, w=np.ones(len(x) + 1))
    with pytest.raises(ValueError, match="finite non-negative"):
        VariableData.from_vals(x, w=np.array([1.0, -0.1, 1.0, 1.0, 1.0]))
    with pytest.raises(ValueError, match="finite non-negative"):
        VariableData.from_vals(x, w=np.array([1.0, np.nan, 1.0, 1.0, 1.0]))
    with pytest.raises(ValueError, match="strictly positive total weight"):
        VariableData.from_vals(x, w=np.array([1.0, 1.0, 1.0, 0.0, 1.0]))


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_falling_factorial_basis_reproduction_and_extrapolation(k: int) -> None:
    """Falling factorial basis reproduces training fits, extrapolates pure polynomials, and handles scalar/zero cases."""
    x = np.array([-2.0, -1.3, -0.4, 0.1, 0.9, 1.5, 2.7, 3.0])
    vd = VariableData.from_vals(x)

    # Arbitrary non-polynomial vector is reproduced identically at every training knot
    y_arb = np.sin(2.0 * x) + 0.3 * np.cos(x)
    fd_arb = FittedData.from_vals(k=k, var_data=vd, fitted_vals=y_arb)
    np.testing.assert_allclose(fd_arb.predict(x), y_arb, atol=1e-12)

    # Pure degree-k polynomial has zero knot coefficients and extrapolates exactly outside [x_min, x_max]
    coeffs = [0.5**d for d in range(k + 1)]

    def poly(t: np.ndarray) -> np.ndarray:
        return sum((c * (t**d) for d, c in enumerate(coeffs)), np.zeros_like(t, dtype=np.float64))

    alphas = compute_falling_factorial_coefficients(vd, poly(x), k=k)
    np.testing.assert_allclose(alphas[k + 1 :], 0.0, atol=1e-12)

    fd_poly = FittedData.from_vals(k=k, var_data=vd, fitted_vals=poly(x))
    x_query = np.array([-5.0, -0.75, 0.0, 2.1, 6.0])
    np.testing.assert_allclose(fd_poly.predict(x_query), poly(x_query), rtol=1e-11, atol=1e-11)

    # Scalar x and scalar l evaluation matches matrix evaluation
    h_mat = evaluate_falling_factorial(x_query, x, k, np.arange(1, len(x) + 1))
    assert h_mat.shape == (len(x_query), len(x))
    np.testing.assert_allclose(evaluate_falling_factorial(float(x_query[0]), x, k, 1), [h_mat[0, 0]])
    np.testing.assert_allclose(evaluate_falling_factorial(x_query, x, k, k + 2), h_mat[:, k + 1])

    # All-zero component fast path
    fd_zero = FittedData.from_vals(k=k, var_data=vd, fitted_vals=np.zeros_like(x))
    np.testing.assert_array_equal(fd_zero.predict(x_query), np.zeros_like(x_query))
