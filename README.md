# TrendFilterPy

This project is an implementation of the Trend Filtering method originally outlined in "Adaptive Piecewise Polynomial Esitmation via Trend Filtering" (Tibshirani, 2014) and extended to the multivariate additive case in "Additive Models with Trend Filtering" (Sadhanala & Tibshirani, 2019). This implementation builds on the academic work to resolve a number of practical issues to allow it to be used in real-world situations.

## Concept

This class of methods allow you to fit generalized additive models where each component function is fit using trend filtering. Trend filtering is a method similar to splines that approximates functions using piecewise polynomials of a given order. However, trend filtering uses a clever approach that penalizes the `n`th order discrete total variation of each component function. This means, practically, that you can choose the order of the fit, from piecewise constant to arbitrary polynomial orders, and the knot points are chosen adapatively as part of the fitting procedure, they don't need to be supplied.

Univariate trend filtering has a variety of nice theoretical advantages outlined in (Tibshirani, 2014). Each component function in the additive case has a univariate trend filter fit. This framework also allows for a full selection of outcome distributions just like in a GLM setting.

Mathematically, and in the univariate case ($k=0$), the general idea is to minimize a loss function subject to a penalty. Take unique input values $x$ such that $`x_1 < x_2 < \ldots < x_n`$ For a given order $k \ge 0$ we have:

```math
\underset{\beta \in \mathbb{R}^n}{\arg\min} \; \frac{1}{2} \lVert x - \beta \rVert_2^2 + \lambda \lVert D^{k+1} \beta \rVert_1
```

Where:

```math
D^{1} = \begin{bmatrix}
-1 & 1 & 0 & \ldots & 0 \\
0 & -1 & 1 & \ldots & 0 \\
\vdots \\
0 & 0 & 0 & -1 & 1
\end{bmatrix} \in \mathbb{R}^{(n-1) \times n}
```

We fit a vector $\beta$ where each entry corresponds to a value of $x$. These are our fitted values. The essential part is the way the penalty works. We can see from the $D$ multiplication above that:

```math
\lVert D^{k+1} \beta \rVert_1 = \sum_{i=1}^{n-1} \lvert \beta_{i+1} - \beta_i \rvert
```

The penalty is the absolute value of the difference of *consecutive* fitted values. This is what allows the model to adapatively choose the knot points: consecutive fitted values only change value if the reduction in loss warrants it. The approximation you end up with is piecewise constant in this case, but this penalty generalizes to higher orders.

### Smoothness and Group Sparsity Penalties

In the multivariate generalized additive setting, `TrendFilterPy` follows the Generalized Sparse Additive Models (GSAM) formulation of Haris, Simon, & Shojaie (2019), combining a **smoothness penalty** and a **group sparsity penalty** under a single regularization parameter $\lambda$:

```math
\underset{\beta_0,\, f_1, \ldots, f_p}{\arg\min} \; -\frac{1}{W}\sum_{i=1}^{n} w_i \ell\!\left(y_i,\, \beta_0 + \sum_{j=1}^{p} f_j(x_{ij})\right) + \lambda^2 \sum_{j=1}^{p} \lVert D^{(x_j, k+1)} f_j \rVert_1 + \lambda \sum_{j=1}^{p} \lVert f_j \rVert_n
```

subject to the weighted centering constraint $`\sum_{i=1}^{n} w_i f_j(x_{ij}) = 0`$ for each feature $j$, where $`W = \sum_{i=1}^{n} w_i`$ and $`\lVert f_j \rVert_n = \sqrt{\frac{1}{W}\sum_{i=1}^{n} w_i f_j(x_{ij})^2}`$ is the empirical $`L_2`$ norm of component $j$.

- **Smoothness penalty ($`\lambda^2 \lVert D^{(x_j, k+1)} f_j \rVert_1`$)**: Controls the shape of each component by penalizing its $(k+1)$-th order discrete differences, driving most differences to zero so that $`f_j`$ is a piecewise degree-$k$ polynomial with adaptively selected knots, as outlined above in the univariate case.
- **Group sparsity penalty ($`\lambda \lVert f_j \rVert_n`$)**: Acts as a group lasso over each component function $`f_j`$. Because it penalizes the unsquared empirical $`L_2`$ norm, it shrinks entire uninformative components to zero for sufficiently large $\lambda$, providing automatic variable selection.

Coupling the two penalties as $\lambda^2$ and $\lambda$ keeps tuning to a single hyperparameter (`lam`). As `lam` increases, components first lose knots and become smoother, then shrink in amplitude, and eventually become identically zero.

## Usage

The main estimators are fully `sklearn` compatible and available through `TrendFilterRegressor` and `TrendFilterRegressorCV`. There variety of prediction functions: `predict` which predicts the mean response on the outcome scale, `predict_linear` which predicts on the link scale, and `predict_components` which provides the predicted value of each component separately. There are two other useful class methods: `get_knots` which provides the values for each variable that were selected as knot points, and `marginal_effects` which returns the full marginal relationship fitted by the model for each input variable.

`TrendFilterRegressorCV` implements cross validation to select the regularization parameter `lam`. By default, it tries a log-spaced grid of values that ends with the value for `lam` that results in an intercept-only model. Warm starts are used to speed up the fitting process.

Commonly used exponential family distributions with varying link functions are available in `losses`. A base class is provided there if custom losses are needed.

Unordered categorical features are supported natively via `categorical_features`, which accepts a sequence of integer column indices. Categorical columns can contain strings, integers, or DataFrame categorical types, and are fit with centered per-category effects under the group sparsity penalty (with no smoothness/difference penalty), so uninformative categorical features are shrunk to zero as a group. **Note that this does mean that effect sizes for categorical variables have no regularization at this time, so categories with small sample sizes may behave badly**. Unseen categories at prediction time default to `0.0` (`unknown_categories="zero"`), or can raise an error with `unknown_categories="error"`.

If you can afford to use piecewise constant functions, the fitting process is much faster for them than for $`k > 0`$.

Simple examples on some real and synthetic datasets are available at `/examples`

## Known Issues

For unevenly spaced inputs, which occur in most real-world datasets, the $k$-th order difference matrix $D^{(k+1)}$ divides by spans of adjacent sorted input values $`(x_{i+j} - x_i)`$ whenever $k \ge 1$. When distinct observations are very close together relative to the average spacing $`h = (x_{\max} - x_{\min}) / (n - 1)`$, entries of $D^{(k+1)}$ grow rapidly and the ADMM linear system $`M = W + \rho \tilde{D}^T \tilde{D}`$ becomes ill-conditioned. Once the condition number of $M$ exceeds $\sim 10^{15}\text{--}10^{16}$ (the float64 precision limit), the solver can lose accuracy or fail to converge.

Because the difference matrices are defined recursively, this issue becomes worse with higher $k$. **Note that this issue does not exist for the piecewise constant case ($k=0$) because its difference matrix is always constant regardless of input spacing.**

The table below summarizes the empirical onset of material inaccuracy ($`> 1\%`$ error relative to $\text{std}(y)$ at $n = 100$) and recommended minimum relative spacing $\delta / h$, where $`\delta = \min_i (x_{i+1} - x_i)`$:

| Order `k` | Single close pair onset ($\delta / h$) | Local cluster of $k + 1$ points onset ($\delta / h$) | Recommended minimum $\delta / h$ |
| :---: | :---: | :---: | :---: |
| `1` | $\sim 5 \times 10^{-8}$ | $\sim 5 \times 10^{-8}$ | $\ge 10^{-5}$ |
| `2` | $\sim 10^{-6}$ | $\sim 10^{-3}$ | $\ge 10^{-2}$ ($\ge 10^{-4}$ for isolated pairs) |
| `3` | $\sim 3 \times 10^{-5}$ | $\sim 2 \times 10^{-2}$ | $\ge 10^{-1}$ ($\ge 10^{-3}$ for isolated pairs) |

Larger sample sizes $n$, larger $\lambda$, and heavily skewed features (e.g., log-normal distributions) increase the baseline condition number and tighten these thresholds further—for $k = 3$, even unperturbed random draws from $\text{Uniform}(0, 1)$ can become ill-conditioned at $n \ge 200$.

`TrendFilterPy` monitors the estimated condition number of $M$ during ADMM factorization and emits a `UserWarning` whenever it reaches $10^{14}$. If you encounter this warning, consider rounding or binning near-duplicate feature values (exact duplicates are handled cleanly via knot aggregation) or lowering `k`.

## Algorithm

The fitting algorithms are implemented at `solvers` based on the work referenced in (Sadhanala & Tibshirani, 2019). They have been altered slightly to account for observation weights as well as duplicated observations. 

The original work depends upon sorted and *unique* `x` values for each variable. In real-world datasets you often have multiple observations with a single observed `x` value. We account for that here by fitting on only unique values of each variable with reweighting according to the original data. This also allows us to account for observations weights.

## References

- Haris, A., Simon, N., & Shojaie, A. (2022). Generalized Sparse Additive Models. *Journal of Machine Learning Research*, 23(70), 1–56. https://jmlr.org/papers/v23/20-108.html (arXiv preprint: [arXiv:1903.04641](https://doi.org/10.48550/arXiv.1903.04641))
- Ramdas, A., & Tibshirani, R. J. (2016). Fast and Flexible ADMM Algorithms for Trend Filtering. *Journal of Computational and Graphical Statistics*, 25(3), 839–858. https://doi.org/10.1080/10618600.2015.1054033
- Sadhanala, V., & Tibshirani, R. J. (2019). Additive Models with Trend Filtering. *The Annals of Statistics*, 47(6), 3032–3068. https://doi.org/10.1214/19-AOS1833
- Tibshirani, R. J. (2014). Adaptive Piecewise Polynomial Estimation via Trend Filtering. *The Annals of Statistics*, 42(1), 285–323. https://doi.org/10.1214/13-AOS1189
- Tibshirani, R. J. (2014). Supplement to "Adaptive Piecewise Polynomial Estimation via Trend Filtering". *The Annals of Statistics*, 42(1). https://doi.org/10.1214/13-AOS1189SUPP
