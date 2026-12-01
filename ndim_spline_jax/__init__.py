"""NdimSpline_JAX: N-dimensional natural cubic spline interpolation with JAX.

Equidistant grid on every axis (cardinal B-spline basis):
    from ndim_spline_jax import compute_coefs, make_interpolant

    c = compute_coefs(ndim, y_data)
    s = make_interpolant(a, b, n, c)

Non-equidistant grid (general B-spline basis on a clamped knot vector):
    from ndim_spline_jax import compute_coefs_nonuniform, make_interpolant_nonuniform

    c = compute_coefs_nonuniform(grids, y_data)   # grids: list of N 1-D arrays
    s = make_interpolant_nonuniform(grids, c)

Either interpolant supports:
    val = s(x)                                # evaluate
    val = jax.jit(s)(x)                       # JIT-compiled
    grad_val = jax.grad(s)(x)                 # gradient
    val, grad_val = jax.value_and_grad(s)(x)  # both
    vals = jax.vmap(s)(x_batch)               # batched over query points

Multi-output: data with trailing axes beyond the N grid axes,
y_data.shape = (n_0+1, ..., n_{N-1}+1, *out_shape), gives coefficients of
shape (n_0+3, ..., n_{N-1}+3, *out_shape), and the interpolant returns an array
of shape out_shape (use jax.jacfwd for its derivatives).

Coefficients as a runtime operand (no constant embedded in the compiled program):
    val = evaluate(a, b, n, c, x)             # equidistant
    val = evaluate_nonuniform(grids, c, x)    # non-equidistant

Axes evaluated only at fixed points (e.g. quadrature nodes) can be summed once:
    a_r, b_r, n_r, c_r = contract_axes(a, b, n, c, axes, points)
    vals = evaluate(a_r, b_r, n_r, c_r, x_free)   # shape (P, *out_shape)

The two coefficient conventions are distinct: coefficients from
`compute_coefs` must be used with `make_interpolant` / `evaluate` /
`contract_axes`, and those from `compute_coefs_nonuniform` with the
`*_nonuniform` functions.
"""

from ndim_spline_jax.tdma import (
    compute_coefs,
    solve_1d_spline,
    tdma_solve,
    tridiag_solve,
)
from ndim_spline_jax.interpolant import evaluate, make_interpolant
from ndim_spline_jax.nonuniform import (
    compute_coefs_nonuniform,
    evaluate_nonuniform,
    make_interpolant_nonuniform,
    solve_1d_spline_nonuniform,
)
from ndim_spline_jax.contract import contract_axes, contract_axes_nonuniform

__all__ = [
    "compute_coefs",
    "make_interpolant",
    "evaluate",
    "contract_axes",
    "solve_1d_spline",
    "tdma_solve",
    "tridiag_solve",
    "compute_coefs_nonuniform",
    "make_interpolant_nonuniform",
    "evaluate_nonuniform",
    "contract_axes_nonuniform",
    "solve_1d_spline_nonuniform",
]
