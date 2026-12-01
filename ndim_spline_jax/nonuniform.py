"""N-dimensional natural cubic spline interpolation on non-equidistant grids.

The uniform-grid implementation (`tdma.py` / `interpolant.py`) follows
Habermann & Kindermann (2007) and uses the *cardinal* cubic B-spline basis,
which presupposes a constant grid spacing on every axis. This module lifts
that restriction by using genuine non-uniform cubic B-splines on a clamped
knot vector, evaluated with de Boor's recursion.

Structure preserved from the uniform case:
  - Coefficient tensor shape is (n_0 + 3, ..., n_{N-1} + 3), one axis per
    dimension, so the separable tensor-product (Kronecker) solve still applies:
    a 1-D solve run successively along each axis.
  - Only 4^N coefficients are touched per query, extracted by `dynamic_slice`.
  - Everything is compatible with jax.jit, jax.grad, jax.vmap and jax.hessian.

Knot vector convention
----------------------
For data sites xi_0 < xi_1 < ... < xi_n (n intervals, n+1 points) the clamped
knot vector is

    t = [xi_0, xi_0, xi_0, xi_0, xi_1, ..., xi_{n-1}, xi_n, xi_n, xi_n, xi_n]

of length n+7, so that t[3+i] = xi_i for i = 0..n. It carries n+3 cubic
B-splines B_0 ... B_{n+2}, matching the coefficient count. Because the ends
are clamped, B_0(xi_0) = 1 and B_{n+2}(xi_n) = 1 with all others vanishing
there, hence c_0 = y_0 and c_{n+2} = y_n directly.

NOTE: this coefficient convention is NOT interchangeable with the one used by
`tdma.compute_coefs` / `interpolant.make_interpolant`, which uses an unnormalised
cardinal basis. Coefficients produced here must be evaluated with
`make_interpolant_nonuniform`. The interpolants themselves agree to round-off
on a uniform grid; only the stored numbers differ.

Reference: C. de Boor, *A Practical Guide to Splines*, rev. ed., Springer 2001
(Chapters IX-XIV; the evaluation recursion is BSPLVB).
"""

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from jax import lax

from ndim_spline_jax.tdma import tridiag_solve


def _knot_vector(xi: jnp.ndarray) -> jnp.ndarray:
    """Build the clamped cubic knot vector from data sites.

    Args:
        xi: Strictly increasing data sites, shape (n+1,).

    Returns:
        Knot vector of shape (n+7,) with t[3+i] = xi[i].
    """
    return jnp.concatenate([jnp.repeat(xi[:1], 3), xi, jnp.repeat(xi[-1:], 3)])


def _basis4(t: jnp.ndarray, k: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    """Evaluate the 4 non-zero cubic B-splines on grid interval k.

    Implements de Boor's BSPLVB recursion (degree 0 -> 3). On the interval
    [xi_k, xi_{k+1}) = [t[k+3], t[k+4]) exactly four B-splines are non-zero:
    B_k, B_{k+1}, B_{k+2}, B_{k+3}.

    Every denominator arising here spans at least the interval [t[m], t[m+1]]
    with m = k+3, so it is bounded below by the interval width and can never
    vanish for a valid (non-empty) interval index — the repeated knots at the
    clamped ends are safe.

    Args:
        t: Knot vector, shape (n+7,).
        k: Grid interval index in [0, n-1] (traced integer scalar).
        x: Query coordinate (scalar).

    Returns:
        Basis values [B_k(x), B_{k+1}(x), B_{k+2}(x), B_{k+3}(x)], shape (4,).
    """
    # Local knots t[m-2 .. m+3] with m = k+3, i.e. t[k+1 .. k+6]
    ts = lax.dynamic_slice(t, (k + 1,), (6,))

    # left[i]  = x - t[m+1-i], i = 1..3   ->  L[i-1]
    # right[i] = t[m+i] - x,   i = 1..3   ->  R[i-1]
    L = (x - ts[2], x - ts[1], x - ts[0])
    R = (ts[3] - x, ts[4] - x, ts[5] - x)

    n_vals = [jnp.ones_like(x), None, None, None]
    for r in range(1, 4):
        saved = jnp.zeros_like(x)
        for j in range(r):
            # denominator = t[m+j+1] - t[m+j+1-r] > 0
            term = n_vals[j] / (R[j] + L[r - j - 1])
            n_vals[j] = saved + R[j] * term
            saved = L[r - j - 1] * term
        n_vals[r] = saved

    return jnp.stack(n_vals)


def solve_1d_spline_nonuniform(xi: jnp.ndarray, y_data: jnp.ndarray) -> jnp.ndarray:
    """Compute 1-D natural cubic B-spline coefficients on a non-uniform grid.

    Assembles and solves the (n+1) x (n+1) tridiagonal system consisting of
    the interpolation conditions at the n-1 interior sites plus the two
    natural end conditions s''(xi_0) = s''(xi_n) = 0.

    With h_j = xi_{j+1} - xi_j (and the convention h_{-1} = h_n = 0, which
    reproduces the clamped-end knot spacings automatically), the interior row
    at site xi_i holds the three non-zero basis values

        A_i = B_i(xi_i), B_i^diag = B_{i+1}(xi_i), C_i = B_{i+2}(xi_i)

    given in closed form below, and the natural end conditions reduce to a
    two-term relation between the first (last) three coefficients.

    Args:
        xi: Strictly increasing data sites, shape (n+1,) with n >= 2.
        y_data: Data values at the sites, shape (n+1,).

    Returns:
        B-spline coefficient array of shape (n+3,).
    """
    n = xi.shape[0] - 1

    h = jnp.diff(xi)                                  # shape: (n,), h[j] = h_j
    # hpad[j+1] = h_j, so hpad[0] = h_{-1} = 0 and hpad[n+1] = h_n = 0
    hpad = jnp.concatenate([jnp.zeros(1), h, jnp.zeros(1)])  # shape: (n+2,)

    # Interior sites i = 1..n-1; each slice has shape (n-1,)
    hm2 = hpad[0:n - 1]      # h_{i-2}
    hm1 = hpad[1:n]          # h_{i-1}
    h0 = hpad[2:n + 1]       # h_i
    hp1 = hpad[3:n + 2]      # h_{i+1}

    # Non-zero cubic B-spline values at the interior site xi_i (sum to 1)
    a_in = h0**2 / ((hm1 + h0) * (hm2 + hm1 + h0))
    c_in = hm1**2 / ((hm1 + h0) * (hm1 + h0 + hp1))
    b_in = ((hm2 + hm1) / (hm2 + hm1 + h0) * h0 / (hm1 + h0)
            + (h0 + hp1) / (hm1 + h0 + hp1) * hm1 / (hm1 + h0))

    # Unknowns are c_1 .. c_{n+1}; c_0 = y_0 and c_{n+2} = y_n are known
    # because the knot vector is clamped.
    zero = jnp.zeros(1)
    lower = jnp.concatenate([zero, a_in, -h[n - 1:n]])
    diag = jnp.concatenate([2.0 * h[0:1] + h[1:2], b_in,
                            h[n - 2:n - 1] + 2.0 * h[n - 1:n]])
    upper = jnp.concatenate([-h[0:1], c_in, zero])
    rhs = jnp.concatenate([(h[0:1] + h[1:2]) * y_data[0:1],
                           y_data[1:n],
                           (h[n - 2:n - 1] + h[n - 1:n]) * y_data[n:n + 1]])

    interior = tridiag_solve(lower, diag, upper, rhs)   # shape: (n+1,)

    return jnp.concatenate([y_data[0:1], interior, y_data[n:n + 1]])


def solve_along_axis_nonuniform(xi: jnp.ndarray, data: jnp.ndarray,
                                axis: int) -> jnp.ndarray:
    """Apply the 1-D non-uniform solve along one axis of an N-dim tensor.

    Args:
        xi: Data sites for this axis, shape (n+1,).
        data: N-dimensional array whose `axis` has size n+1.
        axis: Axis along which to solve.

    Returns:
        Array with `axis` expanded from n+1 to n+3.
    """
    data_moved = jnp.moveaxis(data, axis, -1)
    original_shape = data_moved.shape

    batch_size = 1
    for s in original_shape[:-1]:
        batch_size *= s
    data_flat = data_moved.reshape(batch_size, original_shape[-1])

    batched = jax.vmap(lambda yy: solve_1d_spline_nonuniform(xi, yy), in_axes=0)
    result_flat = batched(data_flat)

    result_moved = result_flat.reshape(*original_shape[:-1], result_flat.shape[-1])
    return jnp.moveaxis(result_moved, -1, axis)


def _validate_grids(grids, y_data=None):
    """Check that grids are 1-D, strictly increasing, long enough, and match y_data."""
    checked = []
    for d, g in enumerate(grids):
        g_np = np.asarray(g, dtype=np.float64)
        if g_np.ndim != 1:
            raise ValueError(f"grids[{d}] must be 1-dimensional, got ndim={g_np.ndim}")
        if g_np.size < 3:
            raise ValueError(
                f"grids[{d}] needs at least 3 points (n >= 2 intervals), got {g_np.size}"
            )
        if not np.all(np.diff(g_np) > 0):
            raise ValueError(f"grids[{d}] must be strictly increasing")
        checked.append(g_np)

    if y_data is not None:
        # Trailing axes beyond len(grids) are output axes (multi-output data).
        expected = tuple(g.size for g in checked)
        if tuple(y_data.shape[:len(checked)]) != expected:
            raise ValueError(
                f"y_data shape {tuple(y_data.shape)} does not match grid sizes {expected}"
            )
    return checked


@jax.jit
def _compute_coefs_impl(grids, y_data):
    """Sequential per-axis solve. Traced once per grid-shape combination.

    `grids` is a tuple of 1-D arrays, i.e. a pytree, so jit treats each entry
    as a traced array while the tuple length (= ndim) stays static.
    """
    c = y_data
    for axis, g in enumerate(grids):
        c = solve_along_axis_nonuniform(g, c, axis)
    return c


def compute_coefs_nonuniform(grids, y_data: jnp.ndarray) -> jnp.ndarray:
    """Compute N-dimensional natural cubic spline coefficients on a non-uniform grid.

    Applies the 1-D non-uniform solve successively along each axis, exploiting
    the Kronecker structure of tensor-product splines. Each of the N passes
    touches the whole tensor once and solves M^{N-1} tridiagonal systems of
    size M in O(M) each, so the cost is O(N * M^N) for M points per axis --
    the same as the uniform case, with a comparable constant.

    Multi-output: axes of `y_data` beyond the first N = len(grids) are output
    axes. They are carried along unchanged, which is the same as solving each
    output separately and stacking the results.

    Args:
        grids: Sequence of N strictly increasing 1-D coordinate arrays,
            grids[d] having shape (n_d + 1,) with n_d >= 2. Spacing may vary
            freely within and between axes.
        y_data: Data values on the grid,
            shape (n_0 + 1, ..., n_{N-1} + 1) or (n_0 + 1, ..., n_{N-1} + 1, *out_shape).

    Returns:
        Coefficient tensor of shape (n_0 + 3, ..., n_{N-1} + 3, *out_shape).

    Raises:
        ValueError: If a grid is not strictly increasing, is too short, or if
            the leading axes of y_data do not match the grid sizes.
    """
    y_data = jnp.asarray(y_data, dtype=jnp.float64)
    if len(grids) > y_data.ndim:
        raise ValueError(
            f"len(grids)={len(grids)} exceeds y_data.ndim={y_data.ndim}: "
            f"y_data shape {tuple(y_data.shape)} does not match grid sizes"
        )
    grids_np = _validate_grids(grids, y_data)

    return _compute_coefs_impl(tuple(jnp.asarray(g) for g in grids_np), y_data)


def _check_coef_shape_nonuniform(sizes, c: jnp.ndarray) -> None:
    """Shape-only check of c against the grid sizes (number of sites per axis)."""
    ndim = len(sizes)
    if c.ndim < ndim:
        raise ValueError(f"c.ndim={c.ndim} is smaller than len(grids)={ndim}")
    expected = tuple(int(m) + 2 for m in sizes)
    if tuple(c.shape[:ndim]) != expected:
        raise ValueError(f"c shape {tuple(c.shape)} does not match expected {expected} "
                         f"(grid size + 2 per dimension, then optional output axes)")


def _interval_nonuniform(sites_d: jnp.ndarray, x_d: jnp.ndarray) -> jnp.ndarray:
    """Grid interval containing x_d, clamped to [0, n_d - 1] (int64 scalar).

    The clamp makes x_d == xi_n (and any out-of-domain query) use a valid
    boundary interval.
    """
    n_d = sites_d.shape[0] - 1
    return jnp.clip(
        jnp.searchsorted(sites_d, x_d, side="right").astype(jnp.int64) - 1,
        0, n_d - 1,
    )


def _evaluate_nonuniform(sites, knots, c: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    """Core evaluation; sites/knots are lists of N 1-D arrays, c (n+3, ..., *out_shape)."""
    ndim = len(sites)
    x = jnp.asarray(x, dtype=jnp.float64)

    starts = []
    basis_list = []
    for d in range(ndim):
        k = _interval_nonuniform(sites[d], x[d])
        starts.append(k)
        basis_list.append(_basis4(knots[d], k, x[d]))

    out_shape = tuple(c.shape[ndim:])
    c_local = lax.dynamic_slice(c, tuple(starts) + (0,) * len(out_shape),
                                (4,) * ndim + out_shape)

    # Contract the 4^N block against the per-axis basis vectors; each tensordot
    # contracts the leading axis, so the output axes remain.
    result = c_local
    for d in range(ndim):
        result = jnp.tensordot(result, basis_list[d], axes=([0], [0]))

    return result


def evaluate_nonuniform(grids, c, x) -> jnp.ndarray:
    """Evaluate the non-uniform N-dimensional spline at one query point.

    Pure function of all its inputs. Under `jax.jit`, pass `c` (and, if they
    vary, the grids) as arguments of the jitted function so they stay runtime
    operands instead of constants embedded in the compiled program.

    Unlike `make_interpolant_nonuniform`, the grids are NOT checked for being
    strictly increasing here (they may be traced); only shapes are checked.
    Pass the same grids that were given to `compute_coefs_nonuniform`.

    Evaluation outside the domain is not interpolation: the interval index is
    clamped, so a query beyond the grid extrapolates the boundary cubic piece.

    Args:
        grids: Sequence of N strictly increasing 1-D coordinate arrays,
            grids[d] of shape (n_d + 1,).
        c: Coefficient tensor from `compute_coefs_nonuniform`,
            shape (n_0 + 3, ..., n_{N-1} + 3) or (n_0 + 3, ..., n_{N-1} + 3, *out_shape).
        x: Query point, shape (N,), in the units of the grid coordinates.

    Returns:
        Interpolated value, shape out_shape (a scalar when c has no output axes).

    Raises:
        ValueError: If the shape of `c` is inconsistent with the grid sizes.
    """
    sites = [jnp.asarray(g, dtype=jnp.float64) for g in grids]
    c = jnp.asarray(c, dtype=jnp.float64)
    _check_coef_shape_nonuniform([s.shape[0] for s in sites], c)
    knots = [_knot_vector(s) for s in sites]
    return _evaluate_nonuniform(sites, knots, c, x)


def make_interpolant_nonuniform(grids, c: jnp.ndarray):
    """Create an N-dimensional spline interpolant on a non-uniform grid.

    Returns a pure function s(x) taking a query point of shape (N,) and
    returning the interpolated value, shape out_shape (a scalar when `c` has
    no output axes). Compatible with jax.jit, jax.grad (scalar output),
    jax.jacfwd, jax.value_and_grad, jax.hessian and jax.vmap.

    Only 4^N coefficients (times the output axes) are extracted per query via
    `dynamic_slice`.

    Evaluation outside the domain is not defined: the interval index is
    clamped to [0, n_d - 1], so a query beyond the grid silently extrapolates
    the boundary cubic piece. Guard the domain in the caller.

    The closure holds `c` as a constant. For a large table used inside
    `jax.jit`, prefer `evaluate_nonuniform` with `c` passed as an argument.

    Args:
        grids: Sequence of N strictly increasing 1-D coordinate arrays,
            the same ones passed to `compute_coefs_nonuniform`.
        c: Coefficient tensor from `compute_coefs_nonuniform`,
            shape (n_0 + 3, ..., n_{N-1} + 3) or (n_0 + 3, ..., n_{N-1} + 3, *out_shape).

    Returns:
        A function s(x).

    Raises:
        ValueError: If a grid is invalid or its size is inconsistent with `c`.
    """
    grids_np = _validate_grids(grids)
    c = jnp.asarray(c, dtype=jnp.float64)
    _check_coef_shape_nonuniform([g.size for g in grids_np], c)

    sites = [jnp.asarray(g) for g in grids_np]
    knots = [_knot_vector(s) for s in sites]

    def s(x):
        return _evaluate_nonuniform(sites, knots, c, x)

    return s
