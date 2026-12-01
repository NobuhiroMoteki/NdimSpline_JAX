# Changelog

## v1.2.0

Faster repeated evaluation, aimed at the spline as the forward model of a
sampler such as NumPyro NUTS. The interpolant itself is unchanged: values,
gradients and Hessians of existing calls are bit-identical to the `where`
change below (checked on a laptop CPU, uniform and non-uniform paths, inside
and outside the domain). The `where` change itself agrees with v1.1.0 to
round-off.

### Added
- **Multi-output coefficients and interpolants.** Axes of the data beyond the
  N grid axes are output axes. `compute_coefs(ndim, y)` already solved only the
  first `ndim` axes; this is now documented and tested (bit-identical to
  solving each output separately and stacking). `compute_coefs_nonuniform`
  accepts them too. `make_interpolant`, `make_interpolant_nonuniform` and the
  new `evaluate*` functions return an array of shape `out_shape`, computed
  with one interval search, one basis evaluation and one gather for all
  outputs. Use `jax.jacfwd` for derivatives of a vector output.
- **`evaluate(a, b, n, c, x)` and `evaluate_nonuniform(grids, c, x)`**: pure
  functions of the coefficient tensor. Passed as an argument of a jitted
  function, `c` stays a runtime operand instead of a constant compiled into
  the program. `make_interpolant*` are now thin closures over the same code
  (the closure still holds a free variable named `c`).
- **`contract_axes(a, b, n, c, axes, points, deriv=None)` and
  `contract_axes_nonuniform(grids, c, axes, points, deriv=None)`**: sum out,
  once, the axes that are only evaluated at P fixed points. The result is a
  multi-output coefficient tensor over the free axes with P as an output
  axis, so `evaluate(*contract_axes(...), x_free)` gives the spline at all P
  points to round-off. `deriv` (0 or 1 per fixed axis) gives the derivative
  along a fixed axis. Derivation in `docs/theory_note.tex` Section 11.
- Measured on a workload shaped like a particle-property retrieval (5-D table
  50 x 15 x 16 x 13 x 21, 4 outputs, three tables, values at 96 x 1155 points
  and values plus Jacobian at 10 x 1155 points per gradient; RTX A6000,
  float64): 144 ms per gradient with four scalar closures per table, 122 ms
  with one multi-output tensor passed to `evaluate`, 5.9 ms with the three
  fixed axes contracted. Compilation 38 s, 10 s and 6.7 s. Contracting a
  176 MB table takes 0.67 s on a laptop CPU.
- Shape checks: `make_interpolant` and `evaluate` raise `ValueError` when the
  leading shape of `c` does not match `n + 3` (only when `n` is concrete, so
  calls inside a trace keep working).
- `tests/test_multi_output_contract.py`: 28 tests (multi-output against
  stacked scalars, grid-point reproduction, bit-identity of `evaluate*` with
  the closures, coefficients not embedded when passed as an argument, the
  call patterns used by consumers, contraction on grid nodes, at the upper
  bound and off-node, derivatives against `jacfwd` and finite differences,
  validation).
- `docs/theory_note.tex` Section 11 (multi-output evaluation, coefficients as
  operand, pre-contraction with its cost and derivative formulas, measured
  effect).
- `tests/test_interpolant.py::TestBranchFreeBasis`: no `cond` in the jaxpr,
  agreement with an independent NumPy reference inside and up to four cells
  outside the domain, finite gradients outside the domain.

### Changed
- **API change (non-equidistant path):** `compute_coefs_nonuniform` no longer
  rejects data with more axes than grids; the extra trailing axes are output
  axes. Data with fewer axes than grids, or leading axes of the wrong size,
  still raise `ValueError`. `tests/test_nonuniform.py::test_ndim_mismatch` was
  changed accordingly. A forgotten grid now yields a vector-valued
  interpolant, which `jax.grad` rejects.
- `make_interpolant_nonuniform` accepts coefficient tensors with trailing
  output axes; its shape check compares only the grid axes.
- `make_interpolant` (equidistant path): the cardinal basis in
  `interpolant._basis_fn` now selects its two polynomial pieces with
  `jnp.where` instead of `lax.cond`. An unbatched `lax.cond` compiles to a
  real conditional (4N of them per evaluation, twice that under `grad`),
  which blocked XLA fusion. Single-point `value_and_grad` inside a jitted
  loop dropped from 32 to 1.5 us (N=3) and from 57 to 7.3 us (N=5) on CPU.
  In a NumPyro NUTS run with a 5-D, 4-output table the time per gradient
  fell from 21.6 to 13.5 us on CPU (re-measured with the library itself; the
  21.7 -> 11.7 us quoted in commit a38d5cd came from a prototype of the basis
  without the heaviside factor). Batched (`vmap`) evaluation changes
  little, because `vmap` already turned the `cond` into a select.
- Results are unchanged to round-off, also outside the domain (values,
  gradients and Hessians agree to <= 1e-15 relative; jitted batched values
  are bit-identical). The out-of-domain decay to zero is kept.

## v1.1.0

### Added
- **Non-equidistant grid support** (`ndim_spline_jax/nonuniform.py`):
  - `compute_coefs_nonuniform(grids, y_data)`: N-dim coefficients for arbitrary
    strictly-increasing grids, using general cubic B-splines on a clamped knot
    vector instead of the equidistant cardinal basis
  - `make_interpolant_nonuniform(grids, c)`: matching interpolant, evaluated
    with de Boor's recursion (`bsplvb`)
  - `solve_1d_spline_nonuniform(xi, y_data)`: the underlying 1-D solve
- `tridiag_solve(lower, diag, upper, rhs)` in `tdma.py`: Thomas algorithm for
  an arbitrary tridiagonal system (the non-uniform band entries depend on the
  local grid spacings)
- `docs/theory_note.tex`: new Section 9 deriving the non-equidistant
  formulation (clamped knot vector, Cox--de Boor recursion, closed-form
  collocation entries, natural end conditions)
- `tests/test_nonuniform.py`: 44 tests — agreement with
  `scipy.interpolate.CubicSpline(bc_type='natural')`, cross-check against the
  equidistant path on uniform grids, grid-point reproduction in 1-D to 5-D,
  C2 continuity, natural boundary conditions, JAX transform compatibility,
  and input validation

### Fixed
- Corrected the stated complexity of `compute_coefs` from O(N·M<sup>N+1</sup>) to
  **O(N·M<sup>N</sup>)** in `README.md`, `tdma.py` and the v1.0.1 entry below.
  Each of the N passes touches the M<sup>N</sup>-element tensor once and solves
  M<sup>N-1</sup> tridiagonal systems of size M in O(M) each, so the total is
  O(N·M<sup>N</sup>). `docs/theory_note.tex` already derived this correctly; only
  the prose elsewhere was wrong. Measured log-log slope for N=3 is 2.7 (M = 32
  to 128), consistent with M<sup>3</sup> and not M<sup>4</sup>. This is a
  documentation fix only — no behaviour changed.

### Notes
- The equidistant API (`compute_coefs` / `make_interpolant`) is unchanged and
  remains the faster path when the grid is equidistant.
- The two coefficient conventions are **not** interchangeable: the equidistant
  path stores coefficients in the unnormalised cardinal basis (beta = 6B), the
  non-equidistant path in the normalised B-spline basis. Each coefficient
  tensor must be used with its own evaluator. The interpolants themselves agree
  to round-off on an equidistant grid.
- Requires at least 3 points (n >= 2 intervals) per axis; grids must be
  strictly increasing. Violations raise `ValueError`.
- Evaluation outside the grid domain is undefined in both paths: the interval
  index is clamped, so out-of-domain queries silently extrapolate the boundary
  cubic and, far outside, decay to 0. Guard the domain in the caller.

- `benchmark_nonuniform.py`: reproduces the comparison below
- Documentation of the practical limits in N (`README.md` "Practical limits in
  the number of dimensions", `docs/theory_note.tex` Section 10): storage
  (M+2)^N, coefficient computation O(N·M^N), evaluation O(4^N), measured
  behaviour for N = 3..9, accuracy under a fixed data budget, and the resulting
  recommendation (N <= 4 unconstrained, N = 5-6 the intended range, N = 7
  marginal, N >= 8 impractical)
- Documentation of the convergence order: the natural end conditions make the
  interpolant **second order on the closed domain** while it is fourth order in
  the interior (measured h^2.00 vs h^4.03). The boundary defect decays by
  2 - sqrt(3) ~ 0.268 per knot inward, so padding the grid three to four knots
  beyond the queried region restores fourth-order accuracy there.

### Performance (CPU/WSL2, float64, post-warmup)

Reproduce with `python benchmark_nonuniform.py`.

Coefficient computation is O(N·M^N) for both paths with the same constant
(3D, log-log slope 2.73 equidistant vs 2.69 non-equidistant over M = 32..128).

Per-point evaluation, `vmap`-amortised over 200,000 points:

| N | 4^N | equidistant | non-equidistant | ratio |
|---|---|---|---|---|
| 1 | 4 | 6.7 ns | 39.9 ns | 6.0 |
| 2 | 16 | 59.8 ns | 103.1 ns | 1.7 |
| 3 | 64 | 187 ns | 313 ns | 1.7 |
| 4 | 256 | 663 ns | 699 ns | 1.05 |
| 5 | 1024 | 3163 ns | 3340 ns | 1.06 |

Both scale as O(4^N). The non-equidistant path pays a fixed extra cost per
axis — de Boor's recursion rather than direct cardinal-basis evaluation, and
an O(log M) binary search rather than an O(1) division for interval location.
That overhead dominates at N=1 and is largely amortised by N >= 4. Memory use
is identical.

Single-point timings of a jitted interpolant are dominated by ~100 us of
Python dispatch overhead and scatter by more than the difference between the
two paths; they are reported by the benchmark script but should not be used to
compare them.

## v1.0.1

### Added
- `ndim_spline_jax` package with JAX-native implementation:
  - `compute_coefs`: Tensor-product TDMA solver for N-dim coefficient computation — O(N·M<sup>N</sup>)
  - `make_interpolant`: Localized evaluation via `dynamic_slice` — only 4<sup>N</sup> coefficients per query
- `docs/theory_note.tex` / `docs/theory_note.pdf`: LaTeX technical note with full mathematical derivation
- `technical_note_theory.md`: Markdown version of the technical note
- `benchmark.py`: Reproducible time + memory benchmark script
- `pyproject.toml`: Package metadata
- `tests/`: 42 pytest tests covering correctness, gradients, JIT compatibility, and boundary evaluation

### Changed
- `caller.py` and `caller.ipynb` rewritten to use new `ndim_spline_jax` API
- `jupyter_notebooks/`: All 5 dimension-specific notebooks rewritten with new API
- `README.md`: Updated usage section, added performance comparison table and link to technical note
- No dimension limit (previously hardcoded to N ≤ 5)

### Fixed
- 5D coefficient computation bug in legacy code (missing index in loop)

### Removed
- `caller_new.py`: Replaced by `benchmark.py`

### Performance (5D, n=10, CPU, float64)
| Operation | v0.1.2 | v1.0.1 | Speedup |
|---|---|---|---|
| Coefficient computation | 96.6 s | 0.61 s | 158x |
| JIT eval | 3.1 ms | 106 us | 30x |
| JIT grad | 113.5 ms | 111 us | 1,022x |
| JIT value_and_grad | 113.4 ms | 108 us | 1,046x |

### Legacy
- Old modules (`SplineCoefs_from_GriddedData.py`, `SplineInterpolant.py`) moved to `legacy/`

## v0.1.2

Last release before refactoring. Original NumPy/SciPy implementation.

### Known issues
- 5D coefficient computation bug (missing index)
- Dimension limit: N ≤ 5 (hardcoded per-dimension methods)

## v0.3.4

### Added or Changed
- Project title changed.
- Minor changes in README file

## v0.3.3

### Added or Changed
- Typo correction in README file

## v0.3.2

### Added or Changed
- Minor changes in README file

## v0.3.1

### Added or Changed
- Minor change in README file

## v0.3.0

### Added or Changed
- supports of 1,2,3,4,5 dimensions

## v0.2.2

### Added or Changed
- supports of 3 and 4 dimensions
