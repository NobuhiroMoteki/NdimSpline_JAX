"""Tests for N-dimensional spline interpolation on non-equidistant grids.

Verifies:
  1. 1-D solution matches scipy.interpolate.CubicSpline(bc_type='natural')
  2. On a uniform grid, the non-uniform path reproduces the uniform path
  3. Interpolation at grid points reproduces the input data (1-D to 5-D)
  4. Natural boundary conditions and C2 continuity hold
  5. jax.grad / jit / vmap / hessian compatibility
  6. Input validation
"""

import numpy as np
import numpy.testing as npt
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from scipy.interpolate import CubicSpline

from ndim_spline_jax.tdma import tridiag_solve, compute_coefs
from ndim_spline_jax.interpolant import make_interpolant
from ndim_spline_jax.nonuniform import (
    compute_coefs_nonuniform,
    make_interpolant_nonuniform,
    solve_1d_spline_nonuniform,
    _basis4,
    _knot_vector,
)


# --- Test data generators ---

def make_nonuniform_grid(n_intervals, lo=0.0, hi=1.0, seed=0):
    """Strictly increasing, deliberately irregular grid with n_intervals intervals."""
    rng = np.random.default_rng(seed)
    inner = np.sort(rng.uniform(lo, hi, n_intervals - 1))
    grid = np.concatenate([[lo], inner, [hi]])
    # Guarantee strict monotonicity even if random draws collide
    while np.any(np.diff(grid) <= 1e-9):
        grid = np.linspace(lo, hi, n_intervals + 1) ** 1.7 * (hi - lo) + lo
    return grid


def make_nd_nonuniform(dims, n_intervals, seed=0):
    if isinstance(n_intervals, int):
        n_intervals = [n_intervals] * dims
    grids = [make_nonuniform_grid(n_intervals[d], 0.0, 1.0 + d, seed=seed + d)
             for d in range(dims)]
    mesh = np.meshgrid(*grids, indexing="ij")
    y = np.ones_like(mesh[0])
    for d in range(dims):
        y *= np.sin(1.3 * mesh[d] + 0.2 * d)
    return grids, y


# --- General tridiagonal solver ---

class TestTridiagSolve:
    """tridiag_solve must match a dense solve for arbitrary band entries."""

    @pytest.mark.parametrize("m", [3, 5, 10, 33])
    def test_against_dense(self, m):
        rng = np.random.default_rng(m)
        lower = rng.uniform(0.1, 1.0, m)
        upper = rng.uniform(0.1, 1.0, m)
        # Diagonally dominant, as in the spline systems assembled here
        diag = np.abs(lower) + np.abs(upper) + rng.uniform(1.0, 2.0, m)
        rhs = rng.standard_normal(m)

        A = np.diag(diag) + np.diag(lower[1:], k=-1) + np.diag(upper[:-1], k=1)
        expected = np.linalg.solve(A, rhs)

        result = np.array(tridiag_solve(jnp.array(lower), jnp.array(diag),
                                        jnp.array(upper), jnp.array(rhs)))
        npt.assert_allclose(result, expected, rtol=1e-10, atol=1e-12)

    def test_jit_compatible(self):
        m = 8
        rng = np.random.default_rng(1)
        lower = jnp.array(rng.uniform(0.1, 1.0, m))
        upper = jnp.array(rng.uniform(0.1, 1.0, m))
        diag = jnp.array(np.abs(lower) + np.abs(upper) + 1.5)
        rhs = jnp.array(rng.standard_normal(m))
        npt.assert_allclose(np.array(jax.jit(tridiag_solve)(lower, diag, upper, rhs)),
                            np.array(tridiag_solve(lower, diag, upper, rhs)),
                            atol=1e-14)


# --- B-spline basis ---

class TestBasis:
    """The four local cubic B-splines must form a partition of unity."""

    @pytest.mark.parametrize("n", [3, 6, 15])
    def test_partition_of_unity(self, n):
        xi = jnp.array(make_nonuniform_grid(n, seed=n))
        t = _knot_vector(xi)
        rng = np.random.default_rng(n)
        for _ in range(30):
            k = int(rng.integers(0, n))
            x = float(rng.uniform(float(xi[k]), float(xi[k + 1])))
            vals = np.array(_basis4(t, jnp.int64(k), jnp.float64(x)))
            assert np.all(vals >= -1e-14), "B-spline values must be non-negative"
            npt.assert_allclose(vals.sum(), 1.0, atol=1e-13)


# --- 1D against scipy ---

class TestAgainstScipy1D:
    """The 1-D non-uniform spline must equal scipy's natural cubic spline."""

    @pytest.mark.parametrize("n", [2, 3, 5, 10, 25])
    def test_values(self, n):
        xi = make_nonuniform_grid(n, 0.0, 5.0, seed=n)
        y = np.exp(-0.3 * xi) * np.sin(2.0 * xi)

        c = compute_coefs_nonuniform([xi], jnp.array(y))
        s = make_interpolant_nonuniform([xi], c)
        ref = CubicSpline(xi, y, bc_type="natural")

        xq = np.linspace(xi[0], xi[-1], 201)
        mine = np.array([float(s(jnp.array([v]))) for v in xq])
        npt.assert_allclose(mine, ref(xq), rtol=1e-10, atol=1e-12)

    @pytest.mark.parametrize("func", [np.sin, lambda x: x**3, np.exp])
    def test_various_functions(self, func):
        xi = make_nonuniform_grid(12, 0.1, 3.0, seed=7)
        y = func(xi)

        c = compute_coefs_nonuniform([xi], jnp.array(y))
        s = make_interpolant_nonuniform([xi], c)
        ref = CubicSpline(xi, y, bc_type="natural")

        xq = np.linspace(xi[0], xi[-1], 151)
        mine = np.array([float(s(jnp.array([v]))) for v in xq])
        npt.assert_allclose(mine, ref(xq), rtol=1e-10, atol=1e-12)

    def test_first_derivative(self):
        xi = make_nonuniform_grid(14, 0.0, 4.0, seed=3)
        y = np.cos(1.5 * xi)

        c = compute_coefs_nonuniform([xi], jnp.array(y))
        s = make_interpolant_nonuniform([xi], c)
        ref = CubicSpline(xi, y, bc_type="natural")

        xq = np.linspace(xi[0], xi[-1], 101)
        g = np.array([float(jax.grad(s)(jnp.array([v]))[0]) for v in xq])
        npt.assert_allclose(g, ref(xq, 1), rtol=1e-9, atol=1e-11)

    def test_extreme_spacing_ratio(self):
        """Grid with a 1000:1 spacing ratio still matches scipy."""
        xi = np.array([0.0, 1e-3, 2e-3, 1.0, 2.0, 5.0, 5.001, 10.0])
        y = np.log1p(xi)

        c = compute_coefs_nonuniform([xi], jnp.array(y))
        s = make_interpolant_nonuniform([xi], c)
        ref = CubicSpline(xi, y, bc_type="natural")

        xq = np.linspace(xi[0], xi[-1], 301)
        mine = np.array([float(s(jnp.array([v]))) for v in xq])
        npt.assert_allclose(mine, ref(xq), rtol=1e-9, atol=1e-11)

    def test_coef_shape(self):
        n = 9
        xi = make_nonuniform_grid(n, seed=2)
        y = np.sin(xi)
        c = solve_1d_spline_nonuniform(jnp.array(xi), jnp.array(y))
        assert c.shape == (n + 3,)


# --- Consistency with the uniform-grid implementation ---

class TestUniformConsistency:
    """On an equidistant grid the two code paths must agree to round-off."""

    @pytest.mark.parametrize("dims,n", [(1, 10), (2, 7), (3, 5)])
    def test_matches_uniform_path(self, dims, n):
        a = [0.0] * dims
        b = [np.pi] * dims
        n_list = [n] * dims
        grids = [np.linspace(a[d], b[d], n_list[d] + 1) for d in range(dims)]
        mesh = np.meshgrid(*grids, indexing="ij")
        y = np.ones_like(mesh[0])
        for d in range(dims):
            y *= np.sin(mesh[d])

        s_uni = make_interpolant(a, b, n_list, compute_coefs(dims, jnp.array(y)))
        s_non = make_interpolant_nonuniform(
            grids, compute_coefs_nonuniform(grids, jnp.array(y))
        )

        rng = np.random.default_rng(42)
        pts = rng.uniform(0.05, np.pi - 0.05, size=(40, dims))
        v_uni = np.array([float(s_uni(jnp.array(p))) for p in pts])
        v_non = np.array([float(s_non(jnp.array(p))) for p in pts])
        npt.assert_allclose(v_non, v_uni, rtol=1e-10, atol=1e-12)


# --- Grid point interpolation in N dimensions ---

class TestGridPointInterpolation:
    """The interpolant must reproduce the input data at every grid point."""

    @pytest.mark.parametrize("dims,n", [(1, 10), (2, 6), (3, 4)])
    def test_all_grid_points(self, dims, n):
        grids, y = make_nd_nonuniform(dims, n, seed=11)
        c = compute_coefs_nonuniform(grids, jnp.array(y))
        s = make_interpolant_nonuniform(grids, c)

        idx_grids = np.meshgrid(*[np.arange(g.size) for g in grids], indexing="ij")
        flat = np.stack([g.ravel() for g in idx_grids], axis=1)
        for idx in flat:
            x = jnp.array([grids[d][idx[d]] for d in range(dims)])
            npt.assert_allclose(float(s(x)), y[tuple(idx)], rtol=1e-9, atol=1e-11)

    @pytest.mark.parametrize("dims,n", [(4, 3), (5, 3)])
    def test_grid_points_sample_highdim(self, dims, n):
        """Sample of grid points for 4-D and 5-D (full enumeration is costly)."""
        grids, y = make_nd_nonuniform(dims, n, seed=5)
        c = compute_coefs_nonuniform(grids, jnp.array(y))
        s = make_interpolant_nonuniform(grids, c)

        rng = np.random.default_rng(9)
        for _ in range(20):
            idx = tuple(rng.integers(0, n + 1, size=dims))
            x = jnp.array([grids[d][idx[d]] for d in range(dims)])
            npt.assert_allclose(float(s(x)), y[idx], rtol=1e-9, atol=1e-11)

    def test_coef_shape_nd(self):
        n_list = [4, 6, 5]
        grids, y = make_nd_nonuniform(3, n_list, seed=4)
        c = compute_coefs_nonuniform(grids, jnp.array(y))
        assert c.shape == tuple(n + 3 for n in n_list)

    def test_at_domain_corners(self):
        grids, y = make_nd_nonuniform(2, 6, seed=13)
        c = compute_coefs_nonuniform(grids, jnp.array(y))
        s = make_interpolant_nonuniform(grids, c)

        for i in (0, -1):
            for j in (0, -1):
                x = jnp.array([grids[0][i], grids[1][j]])
                npt.assert_allclose(float(s(x)), y[i, j], rtol=1e-9, atol=1e-11)


# --- Spline properties ---

class TestSplineProperties:
    """Natural boundary conditions, C2 continuity, cubic reproduction."""

    def test_natural_boundary_conditions(self):
        xi = make_nonuniform_grid(12, 0.0, 3.0, seed=6)
        y = np.exp(-xi) * np.sin(3.0 * xi)
        s = make_interpolant_nonuniform(
            [xi], compute_coefs_nonuniform([xi], jnp.array(y))
        )
        d2 = lambda v: float(jax.hessian(s)(jnp.array([v]))[0, 0])
        npt.assert_allclose(d2(xi[0] + 1e-10), 0.0, atol=1e-7)
        npt.assert_allclose(d2(xi[-1] - 1e-10), 0.0, atol=1e-7)

    def test_c2_continuity_across_knots(self):
        xi = make_nonuniform_grid(10, 0.0, 2.0, seed=8)
        y = np.sin(2.0 * xi) + 0.3 * xi**2
        s = make_interpolant_nonuniform(
            [xi], compute_coefs_nonuniform([xi], jnp.array(y))
        )
        d2 = lambda v: float(jax.hessian(s)(jnp.array([v]))[0, 0])
        eps = 1e-6
        for k in xi[1:-1]:
            npt.assert_allclose(d2(k - eps), d2(k + eps), rtol=1e-4, atol=1e-5)

    def test_reproduces_cubic_away_from_boundary(self):
        """A cubic polynomial is reproduced exactly in the interior region.

        Natural end conditions force s'' = 0 at the ends, so a general cubic
        cannot be reproduced globally; check the middle of a fine grid.
        """
        xi = make_nonuniform_grid(40, 0.0, 4.0, seed=21)
        poly = lambda v: 1.0 - 2.0 * v + 0.5 * v**2 + 0.25 * v**3
        y = poly(xi)
        s = make_interpolant_nonuniform(
            [xi], compute_coefs_nonuniform([xi], jnp.array(y))
        )
        xq = np.linspace(1.5, 2.5, 50)
        mine = np.array([float(s(jnp.array([v]))) for v in xq])
        npt.assert_allclose(mine, poly(xq), rtol=1e-4, atol=1e-4)


# --- JAX transform compatibility ---

class TestJaxTransforms:
    """jit, grad, value_and_grad, vmap and hessian must all work."""

    def _setup(self, dims=3, n=5):
        grids, y = make_nd_nonuniform(dims, n, seed=17)
        c = compute_coefs_nonuniform(grids, jnp.array(y))
        return grids, make_interpolant_nonuniform(grids, c)

    def test_jit(self):
        grids, s = self._setup()
        x = jnp.array([float(g[2]) * 0.9 for g in grids])
        npt.assert_allclose(float(jax.jit(s)(x)), float(s(x)), atol=1e-14)

    def test_grad_matches_finite_difference(self):
        grids, s = self._setup()
        x = np.array([float(g[2]) for g in grids])
        g_jax = np.array(jax.grad(s)(jnp.array(x)))

        eps = 1e-6
        g_fd = np.zeros_like(x)
        for d in range(len(x)):
            xp, xm = x.copy(), x.copy()
            xp[d] += eps
            xm[d] -= eps
            g_fd[d] = (float(s(jnp.array(xp))) - float(s(jnp.array(xm)))) / (2 * eps)
        npt.assert_allclose(g_jax, g_fd, rtol=1e-5, atol=1e-6)

    def test_value_and_grad(self):
        grids, s = self._setup()
        x = jnp.array([float(g[3]) * 0.8 for g in grids])
        val, grad = jax.value_and_grad(s)(x)
        npt.assert_allclose(float(val), float(s(x)), atol=1e-14)
        npt.assert_allclose(np.array(grad), np.array(jax.grad(s)(x)), atol=1e-14)

    def test_vmap(self):
        grids, s = self._setup()
        rng = np.random.default_rng(31)
        pts = np.stack([rng.uniform(float(g[0]), float(g[-1]), 12) for g in grids],
                       axis=1)
        batched = np.array(jax.vmap(s)(jnp.array(pts)))
        single = np.array([float(s(jnp.array(p))) for p in pts])
        npt.assert_allclose(batched, single, atol=1e-14)

    def test_jit_vmap_grad(self):
        grids, s = self._setup()
        rng = np.random.default_rng(32)
        pts = jnp.array(np.stack(
            [rng.uniform(float(g[0]), float(g[-1]), 8) for g in grids], axis=1))
        g_batched = np.array(jax.jit(jax.vmap(jax.grad(s)))(pts))
        g_single = np.array([np.array(jax.grad(s)(p)) for p in pts])
        npt.assert_allclose(g_batched, g_single, atol=1e-13)

    def test_hessian(self):
        grids, s = self._setup(dims=2, n=6)
        x = jnp.array([float(g[3]) for g in grids])
        h = np.array(jax.hessian(s)(x))
        assert h.shape == (2, 2)
        npt.assert_allclose(h, h.T, atol=1e-12)


# --- Input validation ---

class TestValidation:
    """Invalid grids must raise ValueError rather than fail silently."""

    def test_non_increasing_grid(self):
        xi = np.array([0.0, 1.0, 0.5, 2.0])
        with pytest.raises(ValueError, match="strictly increasing"):
            compute_coefs_nonuniform([xi], jnp.array(np.sin(xi)))

    def test_duplicate_points(self):
        xi = np.array([0.0, 1.0, 1.0, 2.0])
        with pytest.raises(ValueError, match="strictly increasing"):
            compute_coefs_nonuniform([xi], jnp.array(np.sin(xi)))

    def test_too_few_points(self):
        xi = np.array([0.0, 1.0])
        with pytest.raises(ValueError, match="at least 3 points"):
            compute_coefs_nonuniform([xi], jnp.array(np.sin(xi)))

    def test_shape_mismatch(self):
        xi = np.linspace(0, 1, 6)
        with pytest.raises(ValueError, match="does not match grid sizes"):
            compute_coefs_nonuniform([xi], jnp.array(np.zeros(5)))

    def test_ndim_mismatch(self):
        # Since v1.2.0 trailing axes beyond len(grids) are output axes, so
        # y_data of shape (5, 6, 4) on these grids is valid (4 outputs). Still
        # invalid: fewer axes than grids, or leading axes of the wrong size.
        grids = [np.linspace(0, 1, 5), np.linspace(0, 1, 6)]
        with pytest.raises(ValueError, match="does not match grid sizes"):
            compute_coefs_nonuniform(grids, jnp.array(np.zeros(5)))
        with pytest.raises(ValueError, match="does not match grid sizes"):
            compute_coefs_nonuniform(grids, jnp.array(np.zeros((6, 5, 4))))

    def test_coef_shape_mismatch(self):
        grids = [np.linspace(0, 1, 5), np.linspace(0, 1, 6)]
        with pytest.raises(ValueError, match="does not match expected"):
            make_interpolant_nonuniform(grids, jnp.zeros((8, 8)))
