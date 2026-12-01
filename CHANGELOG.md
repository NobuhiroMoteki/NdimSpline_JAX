# Changelog

## Unreleased

### Changed
- `make_interpolant` (equidistant path): the cardinal basis in
  `interpolant._basis_fn` now selects its two polynomial pieces with
  `jnp.where` instead of `lax.cond`. An unbatched `lax.cond` compiles to a
  real conditional (4N of them per evaluation, twice that under `grad`),
  which blocked XLA fusion. Single-point `value_and_grad` inside a jitted
  loop dropped from 32 to 1.5 us (N=3) and from 57 to 7.3 us (N=5) on CPU.
  In a NumPyro NUTS run with a 5-D, 4-output table the time per gradient
  fell from 21.7 to 11.7 us on CPU. Batched (`vmap`) evaluation changes
  little, because `vmap` already turned the `cond` into a select.
- Results are unchanged to round-off, also outside the domain (values,
  gradients and Hessians agree to <= 1e-15 relative; jitted batched values
  are bit-identical). The out-of-domain decay to zero is kept.

### Added
- `tests/test_interpolant.py::TestBranchFreeBasis`: no `cond` in the jaxpr,
  agreement with an independent NumPy reference inside and up to four cells
  outside the domain, finite gradients outside the domain.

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
