#!/usr/bin/env python3
"""Benchmark: equidistant vs non-equidistant grid path (time + memory).

Reproduces the comparison table in CHANGELOG.md for v1.1.0.

Both paths perform the same 4^N contraction per evaluation. The
non-equidistant path pays a modest constant on top: de Boor's recursion is
more work than evaluating the cardinal basis directly, and locating the
interval costs O(log M) by binary search rather than O(1) by division.

IMPORTANT: single-point timings of a jitted function are dominated by Python
dispatch overhead (~100 us), which swamps the actual arithmetic and makes the
two paths look indistinguishable (or even inverted, run to run). The
`vmap`-amortised per-point figures reported at the end are the meaningful
measure of evaluation cost; the single-point rows are kept only because they
reflect what a caller evaluating one point at a time actually experiences.
"""
import numpy as np
import time
import tracemalloc

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax import jit, grad, value_and_grad, vmap

from ndim_spline_jax import (
    compute_coefs,
    make_interpolant,
    compute_coefs_nonuniform,
    make_interpolant_nonuniform,
)


def make_grids(a, b, n, uniform, seed=0):
    """Build one coordinate array per axis, equidistant or deliberately irregular."""
    if uniform:
        return [np.linspace(a[d], b[d], n[d] + 1) for d in range(len(a))]

    rng = np.random.default_rng(seed)
    grids = []
    for d in range(len(a)):
        inner = np.sort(rng.uniform(a[d], b[d], n[d] - 1))
        grids.append(np.concatenate([[a[d]], inner, [b[d]]]))
    return grids


def make_data(grids):
    mesh = np.meshgrid(*grids, indexing="ij")
    y_data = np.ones_like(mesh[0])
    for m in mesh:
        y_data *= np.sin(m)
    return y_data


def _timeit(fn, *args, n_iter):
    """Post-warmup average wall time and peak traced memory of fn(*args)."""
    jax.block_until_ready(fn(*args))

    tracemalloc.start()
    t0 = time.perf_counter()
    for _ in range(n_iter):
        result = fn(*args)
    jax.block_until_ready(result)
    elapsed = (time.perf_counter() - t0) / n_iter
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return elapsed, peak


def bench(a, b, n, x, x_batch, uniform, n_iter=1000):
    grids = make_grids(a, b, n, uniform)
    y_data = make_data(grids)
    N = len(a)

    if uniform:
        coef_fn = lambda: compute_coefs(N, jnp.array(y_data))
    else:
        coef_fn = lambda: compute_coefs_nonuniform(grids, jnp.array(y_data))

    t_coef, mem_coef = _timeit(coef_fn, n_iter=1)

    c = coef_fn()
    s = make_interpolant(a, b, n, c) if uniform else \
        make_interpolant_nonuniform(grids, c)

    # Query points must lie inside the (possibly irregular) grid on every axis
    x = jnp.array([np.clip(x[d], grids[d][0], grids[d][-1]) for d in range(N)])

    # Build each jitted callable once; creating it inside the timing loop
    # would miss the compilation cache and re-trace on every iteration.
    s_jit = jit(s)
    ds_jit = jit(grad(s))
    vg_jit = jit(value_and_grad(s))
    vmap_jit = jit(vmap(s))

    t_eval, mem_eval = _timeit(s_jit, x, n_iter=n_iter)
    t_grad, mem_grad = _timeit(ds_jit, x, n_iter=n_iter)
    t_vg, mem_vg = _timeit(vg_jit, x, n_iter=n_iter)
    t_vmap, mem_vmap = _timeit(vmap_jit, x_batch, n_iter=max(1, n_iter // 10))

    return {
        "coef": (t_coef, mem_coef),
        "eval": (t_eval, mem_eval),
        "grad": (t_grad, mem_grad),
        "vg": (t_vg, mem_vg),
        "vmap": (t_vmap, mem_vmap),
    }


def fmt_time(t):
    if t < 1e-3:
        return f"{t*1e6:.0f} us"
    if t < 1:
        return f"{t*1e3:.1f} ms"
    return f"{t:.2f} s"


def fmt_mem(nbytes):
    if nbytes < 1024:
        return f"{nbytes} B"
    if nbytes < 1024**2:
        return f"{nbytes/1024:.1f} KB"
    return f"{nbytes/1024**2:.1f} MB"


if __name__ == "__main__":
    a = [0.0, 0.0, 0.0, 0.0, 0.0]
    b = [1.0, 2.0, 3.0, 4.0, 5.0]
    n = [10, 10, 10, 10, 10]
    x = np.array([0.7, 1.0, 1.5, 2.0, 2.5])

    rng = np.random.default_rng(1)
    x_batch = jnp.array(rng.uniform([0.05] * 5, np.array(b) - 0.05, size=(1000, 5)))

    print("Running equidistant benchmark...")
    uni = bench(a, b, n, x, x_batch, uniform=True)
    print("Running non-equidistant benchmark...")
    non = bench(a, b, n, x, x_batch, uniform=False)

    print()
    print("Benchmark: 5D, n=[10,10,10,10,10], CPU, float64, post-warmup")
    header = (f"{'Operation':<26} {'equidistant':<14} {'non-equidist.':<14} "
              f"{'ratio':<8} {'equi (mem)':<12} {'non-eq (mem)':<12}")
    print(header)
    print("-" * len(header))

    rows = [
        ("Coefficient computation", "coef"),
        ("JIT eval", "eval"),
        ("JIT grad", "grad"),
        ("JIT value_and_grad", "vg"),
        ("JIT vmap (1000 points)", "vmap"),
    ]
    for label, key in rows:
        tu, mu = uni[key]
        tn, mn = non[key]
        print(f"{label:<26} {fmt_time(tu):<14} {fmt_time(tn):<14} "
              f"{tn/tu:<8.2f} {fmt_mem(mu):<12} {fmt_mem(mn):<12}")

    print()
    print("NOTE: the single-point rows above are dominated by Python dispatch")
    print("      overhead (~100 us), not by arithmetic. Per-point cost below.")

    # Amortised per-point evaluation cost: the meaningful comparison.
    print()
    print("Per-point evaluation cost, vmap-amortised over 200,000 points")
    print(f"{'N':>3} {'4^N':>7} {'equidistant':>14} {'non-equidist.':>15} {'ratio':>7}")
    print("-" * 50)

    n_pts = 200_000
    rng_pts = np.random.default_rng(2)
    for ndim in (1, 2, 3, 4, 5):
        aa, bb, nn = [0.0] * ndim, [1.0] * ndim, [8] * ndim
        gu = make_grids(aa, bb, nn, uniform=True)
        gn = make_grids(aa, bb, nn, uniform=False)

        su = jit(vmap(make_interpolant(
            aa, bb, nn, compute_coefs(ndim, jnp.array(make_data(gu))))))
        sn = jit(vmap(make_interpolant_nonuniform(
            gn, compute_coefs_nonuniform(gn, jnp.array(make_data(gn))))))

        xb = jnp.array(rng_pts.uniform(0.02, 0.98, size=(n_pts, ndim)))
        tu, _ = _timeit(su, xb, n_iter=5)
        tn, _ = _timeit(sn, xb, n_iter=5)
        print(f"{ndim:>3} {4**ndim:>7} {tu/n_pts*1e9:>11.1f} ns "
              f"{tn/n_pts*1e9:>12.1f} ns {tn/tu:>7.2f}")
