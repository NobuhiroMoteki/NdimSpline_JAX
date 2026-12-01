"""Tests for multi-output coefficients, `evaluate*` and `contract_axes*` (v1.2.0).

Verifies:
  1. Coefficients of multi-output data equal the per-output coefficients stacked
  2. Multi-output interpolants equal the stacked scalar interpolants
  3. evaluate / evaluate_nonuniform equal the closures bit for bit, also with
     the coefficients passed into jax.jit as an argument
  4. Call patterns used by consumers keep working (traced c, vmap over c and
     over y, the closure keeps a free variable named `c`)
  5. contract_axes / contract_axes_nonuniform reproduce the full spline at the
     fixed points (on grid nodes, at the upper bound, off-node), with
     derivatives checked against jacfwd and finite differences
  6. Input validation
"""

import numpy as np
import numpy.testing as npt
import pytest

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from ndim_spline_jax import (
    compute_coefs, make_interpolant, evaluate, contract_axes,
    compute_coefs_nonuniform, make_interpolant_nonuniform, evaluate_nonuniform,
    contract_axes_nonuniform,
)

RTOL, ATOL = 1e-12, 1e-13


def _uniform_case(shape=(9, 7, 8, 6), out=(2,), seed=0):
    rng = np.random.default_rng(seed)
    ndim = len(shape)
    a = rng.uniform(-1.0, 0.0, ndim)
    b = a + rng.uniform(1.0, 3.0, ndim)
    n = [s - 1 for s in shape]
    y = rng.normal(size=tuple(shape) + tuple(out))
    return a, b, n, y


def _nonuniform_grids(a, b, shape, seed=1):
    rng = np.random.default_rng(seed)
    return [np.sort(np.concatenate([[a[d], b[d]], rng.uniform(a[d], b[d], shape[d] - 2)]))
            for d in range(len(shape))]


# --- 1-2. Multi-output coefficients and interpolants ---

class TestMultiOutput:

    def test_compute_coefs_trailing_axes_equal_stack(self):
        a, b, n, y = _uniform_case(shape=(8, 6, 7), out=(2, 3))
        c = compute_coefs(3, jnp.asarray(y))
        assert c.shape == (10, 8, 9, 2, 3)
        for i in range(2):
            for k in range(3):
                ck = compute_coefs(3, jnp.asarray(y[..., i, k]))
                assert np.array_equal(np.asarray(c[..., i, k]), np.asarray(ck))

    def test_interpolant_equals_stacked_scalars(self):
        a, b, n, y = _uniform_case(out=(3,))
        c = compute_coefs(4, jnp.asarray(y))
        s = jax.jit(make_interpolant(a, b, n, c))
        scal = [make_interpolant(a, b, n, c[..., k]) for k in range(3)]
        rng = np.random.default_rng(5)
        for x in a + rng.uniform(0, 1, (20, 4)) * (b - a):
            x = jnp.asarray(x)
            v = np.asarray(s(x))
            assert v.shape == (3,)
            npt.assert_allclose(v, [float(sk(x)) for sk in scal], rtol=RTOL, atol=ATOL)
            J = np.asarray(jax.jacfwd(s)(x))                       # (3, 4)
            Jref = np.stack([np.asarray(jax.grad(sk)(x)) for sk in scal])
            npt.assert_allclose(J, Jref, rtol=RTOL, atol=1e-12)

    def test_grid_point_reproduction_multi(self):
        a, b, n, y = _uniform_case(shape=(6, 5, 7), out=(2,))
        c = compute_coefs(3, jnp.asarray(y))
        s = jax.vmap(make_interpolant(a, b, n, c))
        grids = [np.linspace(a[d], b[d], n[d] + 1) for d in range(3)]
        X = np.stack(np.meshgrid(*grids, indexing="ij"), -1).reshape(-1, 3)
        npt.assert_allclose(np.asarray(s(jnp.asarray(X))), y.reshape(-1, 2), atol=1e-10)

    def test_nonuniform_trailing_axes_equal_stack(self):
        a, b, n, y = _uniform_case(shape=(8, 6, 7), out=(2,))
        grids = _nonuniform_grids(a, b, (8, 6, 7))
        c = compute_coefs_nonuniform(grids, y)
        assert c.shape == (10, 8, 9, 2)
        for k in range(2):
            ck = compute_coefs_nonuniform(grids, y[..., k])
            assert np.array_equal(np.asarray(c[..., k]), np.asarray(ck))
        s = make_interpolant_nonuniform(grids, c)
        x = jnp.asarray([g[0] + 0.37 * (g[-1] - g[0]) for g in grids])
        ref = [float(make_interpolant_nonuniform(grids, c[..., k])(x)) for k in range(2)]
        npt.assert_allclose(np.asarray(s(x)), ref, rtol=RTOL, atol=ATOL)

    def test_nonuniform_grid_point_reproduction_multi(self):
        a, b, n, y = _uniform_case(shape=(6, 5), out=(3,))
        grids = _nonuniform_grids(a, b, (6, 5))
        c = compute_coefs_nonuniform(grids, y)
        s = jax.vmap(make_interpolant_nonuniform(grids, c))
        X = np.stack(np.meshgrid(*grids, indexing="ij"), -1).reshape(-1, 2)
        npt.assert_allclose(np.asarray(s(jnp.asarray(X))), y.reshape(-1, 3), atol=1e-10)


# --- 3. evaluate / evaluate_nonuniform ---

class TestEvaluate:

    def test_evaluate_equals_closure_bitwise(self):
        a, b, n, y = _uniform_case(out=())
        c = compute_coefs(4, jnp.asarray(y))
        s = make_interpolant(a, b, n, c)
        X = jnp.asarray(a + np.random.default_rng(2).uniform(-0.2, 1.2, (50, 4)) * (b - a))
        v_cl = jax.jit(jax.vmap(s))(X)
        v_ev = jax.jit(jax.vmap(lambda x, cc: evaluate(a, b, n, cc, x), (0, None)))(X, c)
        assert np.array_equal(np.asarray(v_cl), np.asarray(v_ev))
        g_cl = jax.jit(jax.vmap(jax.grad(s)))(X)
        g_ev = jax.jit(jax.vmap(jax.grad(lambda x, cc: evaluate(a, b, n, cc, x)), (0, None)))(X, c)
        assert np.array_equal(np.asarray(g_cl), np.asarray(g_ev))

    def test_evaluate_nonuniform_equals_closure_bitwise(self):
        a, b, n, y = _uniform_case(shape=(7, 6, 8), out=())
        grids = _nonuniform_grids(a, b, (7, 6, 8))
        c = compute_coefs_nonuniform(grids, y)
        s = make_interpolant_nonuniform(grids, c)
        X = jnp.asarray(a + np.random.default_rng(3).uniform(-0.2, 1.2, (50, 3)) * (b - a))
        v_cl = jax.jit(jax.vmap(s))(X)
        v_ev = jax.jit(jax.vmap(lambda x, cc: evaluate_nonuniform(grids, cc, x), (0, None)))(X, c)
        assert np.array_equal(np.asarray(v_cl), np.asarray(v_ev))

    def test_coefficients_not_embedded_when_passed_as_argument(self):
        shape = (40, 40, 40)                                   # c: 42^3 doubles = 593 KB
        a, b, n, y = _uniform_case(shape=shape, out=())
        c = compute_coefs(3, jnp.asarray(y))
        f = jax.jit(lambda x, cc: evaluate(a, b, n, cc, x))
        text = f.lower(jnp.zeros(3), c).as_text()
        assert len(text) < c.nbytes / 10

    def test_evaluate_shape_check(self):
        a, b, n, y = _uniform_case(shape=(6, 5), out=())
        c = compute_coefs(2, jnp.asarray(y))
        with pytest.raises(ValueError, match="expected grid shape"):
            evaluate(a, b, [5, 5], c, jnp.zeros(2))
        with pytest.raises(ValueError, match="smaller than"):
            make_interpolant(a, b, n, c[:, 0])


# --- 4. Consumer call patterns ---

class TestConsumerPatterns:

    def test_make_interpolant_with_traced_c(self):
        a, b, n, y = _uniform_case(shape=(7, 6), out=())
        c = compute_coefs(2, jnp.asarray(y))
        x = jnp.asarray(a + 0.4 * (b - a))
        f = jax.jit(lambda cc, xx: make_interpolant(a, b, n, cc)(xx))
        # jit vs eager may differ in the last bit (different fusion)
        npt.assert_allclose(float(f(c, x)), float(make_interpolant(a, b, n, c)(x)),
                            rtol=RTOL, atol=ATOL)

    def test_closure_keeps_free_variable_c(self):
        a, b, n, y = _uniform_case(shape=(7, 6), out=(4,))
        c = compute_coefs(2, jnp.asarray(y))
        s = make_interpolant(a, b, n, c)
        cells = dict(zip(s.__code__.co_freevars, s.__closure__))
        assert cells["c"].cell_contents.shape == c.shape

    def test_vmap_over_tables_nonuniform(self):
        a, b, n, y = _uniform_case(shape=(7, 6), out=())
        grids = _nonuniform_grids(a, b, (7, 6))
        Y = np.stack([y, 2.0 * y, -y])                          # (3, 7, 6)
        C = jax.vmap(lambda yy: compute_coefs_nonuniform(grids, yy))(jnp.asarray(Y))
        pt = jnp.asarray([g[0] + 0.3 * (g[-1] - g[0]) for g in grids])
        v = jax.jit(lambda: jax.vmap(lambda cc: make_interpolant_nonuniform(grids, cc)(pt))(C))()
        ref = [float(make_interpolant_nonuniform(grids, compute_coefs_nonuniform(grids, yy))(pt))
               for yy in Y]
        npt.assert_allclose(np.asarray(v), ref, rtol=RTOL, atol=ATOL)


# --- 5. contract_axes ---

def _fixed_points_uniform(a, b, n, axes):
    """Points on grid nodes, at the upper bound b, and off-node, for the given axes."""
    cols = []
    for ax in axes:
        nodes = np.linspace(a[ax], b[ax], n[ax] + 1)
        off = a[ax] + np.array([0.13, 0.61]) * (b[ax] - a[ax])
        cols.append(np.concatenate([nodes[[0, 2, n[ax] // 2]], [b[ax]], off]))
    mesh = np.meshgrid(*cols, indexing="ij")
    return np.stack(mesh, -1).reshape(-1, len(axes))


def _full_x(x_free, p, axes, ndim):
    x = np.empty(ndim)
    free = [d for d in range(ndim) if d not in axes]
    x[free] = x_free
    x[list(axes)] = p
    return jnp.asarray(x)


class TestContractUniform:

    @pytest.mark.parametrize("axes", [(1, 3), (0,), (2, 0, 3)])
    def test_values_match_full_spline(self, axes):
        a, b, n, y = _uniform_case(out=(2,))
        c = compute_coefs(4, jnp.asarray(y))
        pts = _fixed_points_uniform(a, b, n, axes)
        a_r, b_r, n_r, c_r = contract_axes(a, b, n, c, axes, pts)
        free = [d for d in range(4) if d not in axes]
        assert c_r.shape == tuple(n[d] + 3 for d in free) + (pts.shape[0], 2)
        s_r = make_interpolant(a_r, b_r, n_r, c_r)
        rng = np.random.default_rng(7)
        for x_free in a[free] + rng.uniform(0, 1, (5, len(free))) * (b[free] - a[free]):
            v_r = np.asarray(s_r(jnp.asarray(x_free)))           # (P, 2)
            v_full = np.stack([np.asarray(evaluate(a, b, n, c, _full_x(x_free, p, axes, 4)))
                               for p in pts])
            npt.assert_allclose(v_r, v_full, rtol=RTOL, atol=ATOL)

    def test_single_axis_points_1d(self):
        a, b, n, y = _uniform_case(shape=(7, 8), out=())
        c = compute_coefs(2, jnp.asarray(y))
        pts = np.linspace(a[1], b[1], 5)
        a_r, b_r, n_r, c_r = contract_axes(a, b, n, c, [1], pts)
        assert c_r.shape == (n[0] + 3, 5)
        x0 = a[0] + 0.3 * (b[0] - a[0])
        v = np.asarray(evaluate(a_r, b_r, n_r, c_r, jnp.asarray([x0])))
        ref = [float(evaluate(a, b, n, c, jnp.asarray([x0, p]))) for p in pts]
        npt.assert_allclose(v, ref, rtol=RTOL, atol=ATOL)

    def test_derivative_fixed_axis_jacfwd_and_fd(self):
        axes = (1, 3)
        a, b, n, y = _uniform_case(out=(2,))
        c = compute_coefs(4, jnp.asarray(y))
        pts = _fixed_points_uniform(a, b, n, axes)
        a_r, b_r, n_r, c_d1 = contract_axes(a, b, n, c, axes, pts, deriv=(1, 0))
        _, _, _, c_d3 = contract_axes(a, b, n, c, axes, pts, deriv=[0, 1])
        x_free = a[[0, 2]] + np.array([0.42, 0.71]) * (b[[0, 2]] - a[[0, 2]])
        d1 = np.asarray(evaluate(a_r, b_r, n_r, c_d1, jnp.asarray(x_free)))   # (P, 2)
        d3 = np.asarray(evaluate(a_r, b_r, n_r, c_d3, jnp.asarray(x_free)))
        f = lambda xx: evaluate(a, b, n, c, xx)
        eps = 1e-6
        for i, p in enumerate(pts):
            x = _full_x(x_free, p, axes, 4)
            J = np.asarray(jax.jacfwd(f)(x))                     # (2, 4)
            npt.assert_allclose(d1[i], J[:, 1], rtol=RTOL, atol=1e-11)
            npt.assert_allclose(d3[i], J[:, 3], rtol=RTOL, atol=1e-11)
            for col, d in ((1, d1[i]), (3, d3[i])):
                e = np.zeros(4); e[col] = eps
                fd = (np.asarray(f(x + e)) - np.asarray(f(x - e))) / (2 * eps)
                npt.assert_allclose(d, fd, rtol=1e-6, atol=1e-6)

    def test_free_axis_gradient_through_reduced_spline(self):
        axes = (1, 3)
        a, b, n, y = _uniform_case(out=())
        c = compute_coefs(4, jnp.asarray(y))
        pts = _fixed_points_uniform(a, b, n, axes)
        a_r, b_r, n_r, c_r = contract_axes(a, b, n, c, axes, pts)
        x_free = jnp.asarray(a[[0, 2]] + np.array([0.33, 0.58]) * (b[[0, 2]] - a[[0, 2]]))
        J_r = np.asarray(jax.jacfwd(lambda xf: evaluate(a_r, b_r, n_r, c_r, xf))(x_free))
        for i, p in enumerate(pts):
            g = np.asarray(jax.grad(lambda xx: evaluate(a, b, n, c, xx))(
                _full_x(np.asarray(x_free), p, axes, 4)))
            npt.assert_allclose(J_r[i], g[[0, 2]], rtol=RTOL, atol=1e-11)

    def test_traced_coefficients(self):
        a, b, n, y = _uniform_case(shape=(7, 6, 5), out=())
        c = compute_coefs(3, jnp.asarray(y))
        pts = _fixed_points_uniform(a, b, n, (2,))
        x_free = jnp.asarray(a[:2] + 0.5 * (b[:2] - a[:2]))

        @jax.jit
        def f(cc):
            a_r, b_r, n_r, c_r = contract_axes(a, b, n, cc, (2,), pts)
            return evaluate(a_r, b_r, n_r, c_r, x_free)

        a_r, b_r, n_r, c_r = contract_axes(a, b, n, c, (2,), pts)
        npt.assert_allclose(np.asarray(f(c)), np.asarray(evaluate(a_r, b_r, n_r, c_r, x_free)),
                            rtol=RTOL, atol=ATOL)


class TestContractNonuniform:

    @pytest.mark.parametrize("axes", [(0, 2), (1,)])
    def test_values_and_derivatives(self, axes):
        shape = (8, 6, 7)
        a, b, n, y = _uniform_case(shape=shape, out=(2,))
        grids = _nonuniform_grids(a, b, shape)
        c = compute_coefs_nonuniform(grids, y)
        cols = [np.concatenate([grids[ax][[0, 1, 3, -1]], [grids[ax][0] + 0.57 * (grids[ax][-1] - grids[ax][0])]])
                for ax in axes]
        pts = np.stack(np.meshgrid(*cols, indexing="ij"), -1).reshape(-1, len(axes))
        grids_r, c_r = contract_axes_nonuniform(grids, c, axes, pts)
        free = [d for d in range(3) if d not in axes]
        assert c_r.shape == tuple(shape[d] + 2 for d in free) + (pts.shape[0], 2)
        dv = [1 if j == 0 else 0 for j in range(len(axes))]
        _, c_d = contract_axes_nonuniform(grids, c, axes, pts, deriv=dv)
        x_free = np.array([grids[d][0] + 0.44 * (grids[d][-1] - grids[d][0]) for d in free])
        v_r = np.asarray(evaluate_nonuniform(grids_r, c_r, jnp.asarray(x_free)))
        d_r = np.asarray(evaluate_nonuniform(grids_r, c_d, jnp.asarray(x_free)))
        f = lambda xx: evaluate_nonuniform(grids, c, xx)
        eps = 1e-6
        for i, p in enumerate(pts):
            x = _full_x(x_free, p, axes, 3)
            npt.assert_allclose(v_r[i], np.asarray(f(x)), rtol=RTOL, atol=ATOL)
            J = np.asarray(jax.jacfwd(f)(x))
            npt.assert_allclose(d_r[i], J[:, axes[0]], rtol=RTOL, atol=1e-11)
            e = np.zeros(3); e[axes[0]] = eps
            # Central differences also at the grid ends: beyond them the boundary
            # cubic piece is extrapolated, so the spline stays smooth there.
            fd = (np.asarray(f(x + e)) - np.asarray(f(x - e))) / (2 * eps)
            npt.assert_allclose(d_r[i], fd, rtol=1e-6, atol=1e-6)


# --- 6. Validation ---

class TestContractValidation:

    def _setup(self):
        a, b, n, y = _uniform_case(shape=(6, 5, 7), out=())
        return a, b, n, compute_coefs(3, jnp.asarray(y))

    def test_duplicate_axes(self):
        a, b, n, c = self._setup()
        with pytest.raises(ValueError, match="duplicates"):
            contract_axes(a, b, n, c, (1, 1), np.zeros((2, 2)))

    def test_axis_out_of_range(self):
        a, b, n, c = self._setup()
        with pytest.raises(ValueError, match="out of range"):
            contract_axes(a, b, n, c, (3,), np.zeros(2))

    def test_all_axes(self):
        a, b, n, c = self._setup()
        with pytest.raises(ValueError, match="no free axis"):
            contract_axes(a, b, n, c, (0, 1, 2), np.zeros((2, 3)))

    def test_points_shape(self):
        a, b, n, c = self._setup()
        with pytest.raises(ValueError, match="points must have shape"):
            contract_axes(a, b, n, c, (0, 2), np.zeros((4, 3)))

    def test_deriv_order(self):
        a, b, n, c = self._setup()
        with pytest.raises(ValueError, match="0 or 1"):
            contract_axes(a, b, n, c, (0,), np.zeros(3), deriv=[2])
        with pytest.raises(ValueError, match="one entry per fixed axis"):
            contract_axes(a, b, n, c, (0, 1), np.zeros((3, 2)), deriv=[1])

    def test_traced_grid_rejected(self):
        a, b, n, c = self._setup()
        with pytest.raises(ValueError, match="concrete"):
            jax.jit(lambda aa: contract_axes(aa, b, n, c, (0,), np.zeros(2))[3])(jnp.asarray(a))

    def test_nonuniform_coef_shape(self):
        a, b, n, y = _uniform_case(shape=(6, 5), out=())
        grids = _nonuniform_grids(a, b, (6, 5))
        with pytest.raises(ValueError, match="does not match expected"):
            contract_axes_nonuniform(grids, jnp.zeros((8, 8)), (0,), np.zeros(2))
