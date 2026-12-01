"""Pre-contraction of spline axes evaluated at fixed points.

A tensor-product spline is linear in its coefficients,

    s(x) = sum_{j_0..j_{N-1}} c[j_0, ..., j_{N-1}] prod_d B_{j_d}(x_d),

so when some axes F are only ever evaluated at a fixed set of P points
{x_F^(p)}, the sums over those axes can be done once:

    T[j_free..., p] = sum_{j_F} c[j_free..., j_F] prod_{d in F} B_{j_d}(x_d^(p)).

T is an ordinary multi-output coefficient tensor over the free axes, with the
point index p as an output axis. Evaluating it with `make_interpolant` /
`evaluate` (or their non-uniform counterparts) at free coordinates x_free
returns s(x_free, x_F^(p)) for all p at once, exactly (to round-off). Per
query only a 4^{|free|} block is gathered instead of 4^N blocks for each of
the P points.

Derivatives along the fixed axes are obtained by contracting with the basis
derivatives instead of the basis (``deriv``); derivatives along the free axes
follow from automatic differentiation of the reduced interpolant as usual.
"""

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from jax import lax

from ndim_spline_jax.interpolant import (_basis_on_interval, _check_coef_shape,
                                         _local_interval, _try_concrete)
from ndim_spline_jax.nonuniform import (_basis4, _check_coef_shape_nonuniform,
                                        _interval_nonuniform, _knot_vector,
                                        _validate_grids)

_MAX_DERIV = 1


def _check_axes_points_deriv(ndim: int, axes, points, deriv):
    """Validate the fixed-axis specification; return (axes, points, deriv) normalized."""
    axes = tuple(int(ax) for ax in np.atleast_1d(np.asarray(axes)))
    if len(axes) == 0:
        raise ValueError("axes must name at least one axis to contract")
    if len(set(axes)) != len(axes):
        raise ValueError(f"axes contains duplicates: {axes}")
    if any(ax < 0 or ax >= ndim for ax in axes):
        raise ValueError(f"axes {axes} out of range for a {ndim}-dimensional spline")
    if len(axes) == ndim:
        raise ValueError("contracting every axis leaves no free axis; evaluate the "
                         "spline at the points directly (e.g. jax.vmap(evaluate))")
    nf = len(axes)

    points = jnp.asarray(points, dtype=jnp.float64)
    if points.ndim == 1 and nf == 1:
        points = points[:, None]
    if points.ndim != 2 or points.shape[1] != nf:
        raise ValueError(f"points must have shape (P, {nf}) for {nf} fixed axes, "
                         f"got {tuple(points.shape)}")
    if points.shape[0] == 0:
        raise ValueError("points is empty")

    if deriv is None:
        deriv = (0,) * nf
    deriv = tuple(int(v) for v in np.atleast_1d(np.asarray(deriv)))
    if len(deriv) != nf:
        raise ValueError(f"deriv must have one entry per fixed axis ({nf}), got {deriv}")
    if any(v < 0 or v > _MAX_DERIV for v in deriv):
        raise ValueError(f"deriv entries must be 0 or 1, got {deriv}")
    return axes, points, deriv


def _contract_core(c: jnp.ndarray, points: jnp.ndarray, axes: tuple, basis_fns) -> jnp.ndarray:
    """T[free..., P, *out] from c[..., *out]; basis_fns[j](x) -> (start, (4,) weights).

    The points are processed one at a time with lax.map, so the peak memory is
    one (free coefficients x 4^|F| x out) block rather than P of them.
    """
    ndim_c = c.ndim
    order = sorted(range(len(axes)), key=lambda j: axes[j], reverse=True)

    def one(p):                                              # p: (|F|,)
        starts = [jnp.zeros((), jnp.int64)] * ndim_c
        sizes = list(c.shape)
        weights = []
        for j, ax in enumerate(axes):
            k, w = basis_fns[j](p[j])
            starts[ax] = k
            sizes[ax] = 4
            weights.append(w)
        blk = lax.dynamic_slice(c, tuple(starts), tuple(sizes))
        # Contract from the highest axis down so the lower axis numbers stay valid.
        for j in order:
            blk = jnp.tensordot(blk, weights[j], axes=([axes[j]], [0]))
        return blk                                           # (free coefs..., *out)

    return lax.map(one, points)                              # (P, free coefs..., *out)


def _derivative(f, order: int):
    """Apply jax.jacfwd to a scalar -> (4,) function `order` times."""
    for _ in range(order):
        f = jax.jacfwd(f)
    return f


def contract_axes(a, b, n, c, axes, points, deriv=None):
    """Pre-contract the equidistant spline along axes evaluated at fixed points.

    Returns the grid description and coefficient tensor of the reduced spline
    over the remaining (free) axes. The P fixed points become an output axis
    placed before any existing output axes, so

        a_r, b_r, n_r, c_r = contract_axes(a, b, n, c, axes, points)
        evaluate(a_r, b_r, n_r, c_r, x_free)[p, ...]
            == evaluate(a, b, n, c, x)[...]   with x[axes] = points[p], x[free] = x_free

    to round-off (the summation order differs). Use this when some axes are
    only ever evaluated on a fixed set of nodes (e.g. quadrature nodes in shape
    and orientation) while the others vary: each query then gathers a
    4^{N-|axes|} block instead of 4^N blocks per node.

    Points outside [a, b] on a fixed axis behave as in `evaluate` (clamped
    interval, basis support cut off).

    Args:
        a: Lower bounds, shape (N,), in the units of the grid coordinates.
        b: Upper bounds, shape (N,), same units as `a`.
        n: Number of grid intervals per dimension, shape (N,) (integers).
        c: Coefficient tensor from `compute_coefs`,
            shape (n[0]+3, ..., n[N-1]+3, *out_shape). May be traced.
        axes: Axis indices to contract, a sequence of distinct ints with
            1 <= len(axes) < N. Order defines the columns of `points`.
        points: Fixed points on those axes, shape (P, len(axes)); shape (P,)
            is accepted for a single axis. Same units as `a`.
        deriv: Derivative order along each contracted axis, a sequence of
            len(axes) entries in {0, 1}; None means all 0. Entry 1 gives the
            partial derivative d/dx_axis [units of s per unit of x_axis].

    Returns:
        (a_r, b_r, n_r, c_r): a_r, b_r of shape (N_free,), n_r of shape
        (N_free,), and c_r of shape (n_free[0]+3, ..., n_free[-1]+3, P, *out_shape),
        where the free axes keep their original order.

    Raises:
        ValueError: On invalid axes, points, deriv or coefficient shape.
    """
    a_np, b_np, n_np = (_try_concrete(v) for v in (a, b, n))
    if a_np is None or b_np is None or n_np is None:
        raise ValueError("contract_axes needs concrete a, b, n (it builds a table once, "
                         "outside the traced hot path)")
    a_np = np.asarray(a_np, dtype=np.float64)
    b_np = np.asarray(b_np, dtype=np.float64)
    n_np = np.asarray(n_np, dtype=np.int64)
    ndim = a_np.shape[0]
    c = jnp.asarray(c, dtype=jnp.float64)
    _check_coef_shape(jnp.asarray(n_np), c, ndim)
    axes, points, deriv = _check_axes_points_deriv(ndim, axes, points, deriv)

    a_j = jnp.asarray(a_np)
    h_j = (jnp.asarray(b_np) - a_j) / jnp.asarray(n_np)     # same arithmetic as evaluate
    n_j = jnp.asarray(n_np)

    def make_basis(ax, order):
        def basis(x):
            k = _local_interval(x, a_j[ax], h_j[ax], n_j[ax])
            w = _derivative(lambda xx: _basis_on_interval(xx, a_j[ax], h_j[ax], k), order)(x)
            return k, w
        return basis

    basis_fns = [make_basis(ax, dv) for ax, dv in zip(axes, deriv)]
    T = jax.jit(lambda cc, pp: _contract_core(cc, pp, axes, basis_fns))(c, points)
    free = [d for d in range(ndim) if d not in axes]
    c_r = jnp.moveaxis(T, 0, len(free))                      # (free coefs..., P, *out)
    return (jnp.asarray(a_np[free]), jnp.asarray(b_np[free]),
            jnp.asarray(n_np[free]), c_r)


def contract_axes_nonuniform(grids, c, axes, points, deriv=None):
    """Pre-contract the non-uniform spline along axes evaluated at fixed points.

    Non-uniform counterpart of `contract_axes`:

        grids_r, c_r = contract_axes_nonuniform(grids, c, axes, points)
        evaluate_nonuniform(grids_r, c_r, x_free)[p, ...]
            == evaluate_nonuniform(grids, c, x)[...]   with x[axes] = points[p]

    to round-off. Points outside the grid on a fixed axis extrapolate the
    boundary cubic piece, as in `evaluate_nonuniform`.

    Args:
        grids: Sequence of N strictly increasing 1-D coordinate arrays,
            the same ones passed to `compute_coefs_nonuniform`.
        c: Coefficient tensor from `compute_coefs_nonuniform`,
            shape (n_0+3, ..., n_{N-1}+3, *out_shape). May be traced.
        axes: Axis indices to contract, distinct, 1 <= len(axes) < N.
        points: Fixed points on those axes, shape (P, len(axes)); shape (P,)
            is accepted for a single axis. Units of the grid coordinates.
        deriv: Derivative order along each contracted axis, entries in {0, 1};
            None means all 0.

    Returns:
        (grids_r, c_r): grids_r is the list of the free axes' grids (original
        order), c_r has shape (n_free[0]+3, ..., n_free[-1]+3, P, *out_shape).

    Raises:
        ValueError: On invalid grids, axes, points, deriv or coefficient shape.
    """
    grids_np = _validate_grids(grids)
    ndim = len(grids_np)
    c = jnp.asarray(c, dtype=jnp.float64)
    _check_coef_shape_nonuniform([g.size for g in grids_np], c)
    axes, points, deriv = _check_axes_points_deriv(ndim, axes, points, deriv)

    sites = [jnp.asarray(g) for g in grids_np]
    knots = [_knot_vector(s) for s in sites]

    def make_basis(ax, order):
        def basis(x):
            k = _interval_nonuniform(sites[ax], x)
            w = _derivative(lambda xx: _basis4(knots[ax], k, xx), order)(x)
            return k, w
        return basis

    basis_fns = [make_basis(ax, dv) for ax, dv in zip(axes, deriv)]
    T = jax.jit(lambda cc, pp: _contract_core(cc, pp, axes, basis_fns))(c, points)
    free = [d for d in range(ndim) if d not in axes]
    c_r = jnp.moveaxis(T, 0, len(free))
    return [jnp.asarray(grids_np[d]) for d in free], c_r
