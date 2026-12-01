"""
N-dimensional natural cubic spline interpolant with localized evaluation.

The grid interval is found arithmetically (equidistant grid) and
jax.lax.dynamic_slice extracts only the 4^N local coefficients needed for
evaluation, avoiding loading the entire coefficient tensor into the compute
graph.

Two entry points:
  - `evaluate(a, b, n, c, x)`: pure function of the coefficient tensor. Inside
    `jax.jit`, pass `c` as an argument so it stays a runtime operand instead of
    a constant embedded in the compiled program.
  - `make_interpolant(a, b, n, c)`: returns a closure s(x) over `c`.

Multi-output: the coefficient tensor may carry trailing output axes,
shape (n_0+3, ..., n_{N-1}+3, *out_shape). The interpolant then returns an
array of shape out_shape, computed with one interval search and one gather
for all outputs.

All functions are compatible with jax.jit, jax.grad (scalar output),
jax.jacfwd / jax.jacrev (any output), jax.value_and_grad and jax.vmap.
"""

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from jax import lax


def _basis_fn(t: jnp.ndarray) -> jnp.ndarray:
    """Cardinal B-spline basis function (C2 continuous).

    For |t| <= 1: 4 - 6t^2 + 3|t|^3
    For 1 < |t| < 2: (2 - |t|)^3
    For |t| >= 2: 0

    Both polynomial pieces are evaluated and selected with `jnp.where`
    instead of `lax.cond`. An unbatched `lax.cond` compiles to a real
    conditional, which blocks XLA fusion; this made a single-point
    value_and_grad several times slower inside a NUTS loop. Both pieces
    are finite polynomials, so evaluating the unselected one is harmless
    for values and gradients.

    Args:
        t: Absolute normalized distance.

    Returns:
        Basis function value.
    """
    return jnp.where(
        t <= 1.0,
        4.0 - 6.0 * t**2 + 3.0 * t**3,
        (2.0 - t) ** 3,
    ) * jnp.heaviside(2.0 - t, 1.0)


def _local_interval(x_d: jnp.ndarray, a_d: jnp.ndarray,
                    h_d: jnp.ndarray, n_d: jnp.ndarray) -> jnp.ndarray:
    """Grid interval index of x_d, clamped to [0, n_d - 1] (int64 scalar)."""
    u = (x_d - a_d) / h_d
    return jnp.clip(jnp.floor(u).astype(jnp.int64), 0, n_d - 1)


def _basis_on_interval(x_d: jnp.ndarray, a_d: jnp.ndarray, h_d: jnp.ndarray,
                       interval: jnp.ndarray) -> jnp.ndarray:
    """The 4 basis values of coefficients interval .. interval+3 at x_d.

    The interval is held fixed, so differentiating this function with respect
    to x_d gives the basis derivatives used by automatic differentiation of
    the interpolant (the interval index is piecewise constant in x_d).

    Args:
        x_d: Query coordinate in this dimension (scalar).
        a_d: Lower bound of this dimension (scalar).
        h_d: Grid spacing of this dimension (scalar).
        interval: Grid interval index (int64 scalar).

    Returns:
        Basis values, shape (4,).
    """
    # Normalized coordinate: position in grid units
    u = (x_d - a_d) / h_d

    # The basis function for coefficient index j (0-based) is u(j+1, a, h, x)
    # where u(ii, aa, hh, xx) = basis_fn(|((xx-aa)/hh + 2 - ii)|)
    # For j = interval + k (k=0,1,2,3), ii = j + 1 = interval + k + 1
    # t = |u + 2 - ii| = |u + 2 - (interval + k + 1)| = |u - interval + 1 - k|
    local_u = u - interval.astype(jnp.float64)  # fractional position within interval, in [0,1)

    return jnp.array([
        _basis_fn(jnp.abs(local_u + 1.0)),    # k=0: t = |local_u + 1|
        _basis_fn(jnp.abs(local_u)),           # k=1: t = |local_u|
        _basis_fn(jnp.abs(local_u - 1.0)),     # k=2: t = |local_u - 1|
        _basis_fn(jnp.abs(local_u - 2.0)),     # k=3: t = |local_u - 2|
    ])


def _local_index_and_basis(x_d: jnp.ndarray, a_d: jnp.ndarray,
                            h_d: jnp.ndarray, n_d: jnp.ndarray) -> tuple:
    """Compute the local starting index and 4 basis function values for one dimension.

    For a query point x_d in dimension d, find the grid interval and compute
    the 4 basis function values needed for the local evaluation.

    Args:
        x_d: Query coordinate in this dimension (scalar).
        a_d: Lower bound of this dimension (scalar).
        h_d: Grid spacing of this dimension (scalar).
        n_d: Number of grid intervals in this dimension (scalar).

    Returns:
        (start_idx, basis_vals): start_idx is the coefficient array index
        for the first of the 4 local coefficients; basis_vals is shape (4,).
    """
    # The 4 relevant coefficient indices are: interval, interval+1, interval+2, interval+3
    # In the coefficient array (size n+3), these correspond to the basis functions
    # centered at i = interval+1, interval+2, interval+3, interval+4 (1-based)
    interval = _local_interval(x_d, a_d, h_d, n_d)
    return interval, _basis_on_interval(x_d, a_d, h_d, interval)


def _try_concrete(v):
    """NumPy copy of v if it is concrete (not a tracer), else None."""
    try:
        return np.asarray(v)
    except (jax.errors.TracerArrayConversionError, jax.errors.ConcretizationTypeError):
        return None


def _check_coef_shape(n: jnp.ndarray, c: jnp.ndarray, ndim: int) -> None:
    """Shape-only check of c against the grid; skipped where n is traced."""
    if c.ndim < ndim:
        raise ValueError(f"c.ndim={c.ndim} is smaller than the number of grid "
                         f"dimensions {ndim}")
    n_np = _try_concrete(n)
    if n_np is not None:
        expected = tuple(int(v) + 3 for v in n_np)
        if tuple(c.shape[:ndim]) != expected:
            raise ValueError(f"c shape {tuple(c.shape)} does not start with the expected "
                             f"grid shape {expected} (n + 3 per dimension)")


def _evaluate(a: jnp.ndarray, h: jnp.ndarray, n: jnp.ndarray, c: jnp.ndarray,
              x: jnp.ndarray) -> jnp.ndarray:
    """Core evaluation; a, h, n of shape (N,), c of shape (n+3, ..., *out_shape)."""
    ndim = a.shape[0]
    x = jnp.asarray(x, dtype=jnp.float64)

    # Compute local indices and basis values for each dimension
    starts = []
    basis_list = []
    for d in range(ndim):
        start_d, basis_d = _local_index_and_basis(x[d], a[d], h[d], n[d])
        starts.append(start_d)
        basis_list.append(basis_d)

    # Extract the local 4^N coefficient block (times the output axes)
    out_shape = tuple(c.shape[ndim:])
    start_indices = tuple(starts) + (0,) * len(out_shape)
    slice_sizes = (4,) * ndim + out_shape
    c_local = lax.dynamic_slice(c, start_indices, slice_sizes)

    # Tensor contraction over the 4^N terms:
    # c_local[k0, ..., k_{N-1}, ...] * basis_list[0][k0] * ... * basis_list[N-1][k_{N-1}]
    # Each tensordot contracts the leading axis, so the output axes remain.
    result = c_local
    for d in range(ndim):
        result = jnp.tensordot(result, basis_list[d], axes=([0], [0]))

    return result


def evaluate(a, b, n, c, x) -> jnp.ndarray:
    """Evaluate the N-dimensional spline at one query point.

    Pure function of all its inputs. Under `jax.jit`, pass `c` as an argument
    of the jitted function: it is then a runtime operand and is not embedded
    as a constant in the compiled program, which keeps compilation fast and
    the program small for large tables. Use `jax.vmap` over `x` for many
    points, or over `c` for many tables.

    Evaluation outside [a, b] is not interpolation: the interval index is
    clamped and the basis support is cut off, so the value decays to zero
    within three grid intervals beyond the boundary. Guard the domain in the
    caller.

    Args:
        a: Lower bounds, shape (N,), in the units of the grid coordinates.
        b: Upper bounds, shape (N,), same units as `a`.
        n: Number of grid intervals per dimension, shape (N,) (integers).
        c: Coefficient tensor from `compute_coefs`,
            shape (n[0]+3, ..., n[N-1]+3) or (n[0]+3, ..., n[N-1]+3, *out_shape).
        x: Query point, shape (N,), same units as `a`.

    Returns:
        Interpolated value, shape out_shape (a scalar when c has no output axes).

    Raises:
        ValueError: If the leading shape of `c` does not match `n` + 3
            (checked when `n` is concrete).
    """
    a = jnp.asarray(a, dtype=jnp.float64)
    b = jnp.asarray(b, dtype=jnp.float64)
    n = jnp.asarray(n, dtype=jnp.int64)
    c = jnp.asarray(c, dtype=jnp.float64)
    _check_coef_shape(n, c, a.shape[0])
    return _evaluate(a, (b - a) / n, n, c, x)


def make_interpolant(a, b, n, c):
    """Create an N-dimensional spline interpolant function.

    Returns a pure function s(x) that:
    - Takes a query point x of shape (N,)
    - Returns the interpolated value, shape out_shape (scalar when `c` has no
      output axes)
    - Is compatible with jax.jit, jax.grad (scalar output), jax.jacfwd,
      jax.value_and_grad and jax.vmap

    Uses localized evaluation: only 4^N coefficients (times the output axes)
    are extracted via dynamic_slice instead of scanning the entire tensor.

    The closure holds `c` as a constant. For a large table used inside
    `jax.jit`, prefer `evaluate` with `c` passed as an argument, or create the
    interpolant inside the traced function from a traced `c`.

    Args:
        a: Lower bounds, shape (N,) or list of length N.
        b: Upper bounds, shape (N,) or list of length N.
        n: Number of grid intervals per dimension, shape (N,) or list of length N.
        c: Coefficient tensor from compute_coefs,
            shape (n[0]+3, ..., n[N-1]+3) or (n[0]+3, ..., n[N-1]+3, *out_shape).

    Returns:
        A function s(x) that evaluates the spline at x.

    Raises:
        ValueError: If the leading shape of `c` does not match `n` + 3
            (checked when `n` is concrete).
    """
    a = jnp.array(a, dtype=jnp.float64)
    b = jnp.array(b, dtype=jnp.float64)
    n = jnp.array(n, dtype=jnp.int64)
    c = jnp.array(c, dtype=jnp.float64)
    _check_coef_shape(n, c, a.shape[0])
    h = (b - a) / n

    def s(x):
        return _evaluate(a, h, n, c, x)

    return s
