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

The two coefficient conventions are distinct: coefficients from
`compute_coefs` must be used with `make_interpolant`, and those from
`compute_coefs_nonuniform` with `make_interpolant_nonuniform`.
"""

from ndim_spline_jax.tdma import (
    compute_coefs,
    solve_1d_spline,
    tdma_solve,
    tridiag_solve,
)
from ndim_spline_jax.interpolant import make_interpolant
from ndim_spline_jax.nonuniform import (
    compute_coefs_nonuniform,
    make_interpolant_nonuniform,
    solve_1d_spline_nonuniform,
)

__all__ = [
    "compute_coefs",
    "make_interpolant",
    "solve_1d_spline",
    "tdma_solve",
    "tridiag_solve",
    "compute_coefs_nonuniform",
    "make_interpolant_nonuniform",
    "solve_1d_spline_nonuniform",
]
