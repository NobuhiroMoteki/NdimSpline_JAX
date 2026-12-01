<a name="readme-top"></a>
<!--
*** Thanks for checking out the Best-README-Template. If you have a suggestion
*** that would make this better, please fork the repo and create a pull request
*** or simply open an issue with the tag "enhancement".
*** Don't forget to give the project a star!
*** Thanks again! Now go create something AMAZING! :D
-->



<!-- PROJECT SHIELDS -->
<!--
*** I'm using markdown "reference style" links for readability.
*** Reference links are enclosed in brackets [ ] instead of parentheses ( ).
*** See the bottom of this document for the declaration of the reference variables
*** for contributors-url, forks-url, etc. This is an optional, concise syntax you may use.
*** https://www.markdownguide.org/basic-syntax/#reference-style-links
-->


<!-- PROJECT LOGO -->
<br />
<div align="center">
  <a>
    <img src="images/thumbnail.png" alt="Logo" width="360" height="260">
  </a>
  <h3 align="center">NdimSpline_JAX</h3>
  A multidimensional spline interpolation by Google/JAX

[![Latest Release](https://img.shields.io/github/v/release/NobuhiroMoteki/NdimSpline_JAX)](https://github.com/NobuhiroMoteki/NdimSpline_JAX/releases/latest)

v1.2.0 &nbsp;&middot;&nbsp; Last updated: 2026-12-01

<br />
<br />

🚛The old repository of this project (**ndimsplinejax@nmoteki**) has moved here as my old github account **nmoteki** is no longer maintained!

</div>



<!-- TABLE OF CONTENTS -->
<details>
  <summary>Table of Contents</summary>
  <ol>
    <li>
      <a href="#about-the-project">About The Project</a>
    </li>
    <li>
      <a href="#getting-started">Getting Started</a>
      <ul>
        <li><a href="#prerequisites">Prerequisites</a></li>
        <li><a href="#installation">Installation</a></li>
      </ul>
    </li>
    <li><a href="#usage">Usage</a></li>
    <li><a href="#jupyter notebook version">Jupyter Notebook version</a></li>
    <li><a href="#license">License</a></li>
    <li><a href="#contact">Contact</a></li>
    <li><a href="#acknowledgments">Acknowledgments</a></li>
  </ol>
</details>



<!-- ABOUT THE PROJECT -->
## About The Project

Interpolant is an efficiently-computable mathematical function that models a discrete dataset. Interpolant is an indispensable tool for mathmatically incorpolating observational data to physical simulations or statistical inferences without appreciable biases. This can be contrast to regression models (e.g., multilayer perceptron) that almost always suffers from under-or-over fitting issue to some extent.

There have been many interpolation code/software available; however, I didn't find any multidimensional interpolant compatible with both Just-In-Time compilation and Automatic Differentiation when I starded this project in mid 2022. In my research, I needed such interpolant for applying a recent Hamiltonian-MC code to my Bayesian inverse problem wherein the forward model is only accessible through a pre-computed discrete look-up table. In that case, the forward model, a light-scattering simulator for nonspherical particles, is computationally too complex to execute in place. So, I decided to develop this NdimSpline_JAX. I'd like to share the codes hoping they are useful for scientists and engineers.

### Functionalities:
* `compute_coefs` computes the natural-cubic spline coefficients from scalar y data on an N-dimensional Cartesian grid, using a separable tensor-product approach with O(N·M<sup>N</sup>) complexity, where M is the number of grid points per axis (i.e. linear in the data size M<sup>N</sup>, times the number of axes).
* `make_interpolant` creates a JIT & Autograd compatible interpolant that uses localized evaluation (only 4<sup>N</sup> coefficients per query point).
* `compute_coefs_nonuniform` / `make_interpolant_nonuniform` do the same for **non-equidistant grids** (since v1.1.0), with identical complexity and the same JIT/Autograd compatibility.
* Works for any number of dimensions N (no hardcoded dimension limit, though resources set a practical ceiling around N = 6 — see [Practical limits in N](#practical-limits-in-the-number-of-dimensions)).
* Both interpolants also support batched evaluation through `jax.vmap`, and second derivatives through `jax.hessian`.
* **Multi-output** (since v1.2.0): data with trailing axes beyond the N grid axes give one coefficient tensor for all outputs, and the interpolant returns all of them from one interval search and one gather.
* `evaluate` / `evaluate_nonuniform` (since v1.2.0) take the coefficient tensor as an argument, so inside `jax.jit` it stays a runtime operand instead of a constant compiled into the program.
* `contract_axes` / `contract_axes_nonuniform` (since v1.2.0) sum out, once, the axes that are only ever evaluated at fixed points (e.g. quadrature nodes). Each later query then costs 4<sup>N−|fixed|</sup> instead of 4<sup>N</sup> per point. See [Repeated evaluation](#repeated-evaluation-nuts-forward-models-v120).

#### Choosing between the two:
* If every axis is equidistant, either pair works; `compute_coefs` / `make_interpolant` is the simpler API since it only needs `(a, b, n)`.
* Otherwise use the `*_nonuniform` pair. Grid spacing may vary freely both within and between axes; the only requirements are that each axis is strictly increasing and has at least 3 points.
* Coefficient computation costs the same for both. Per-point evaluation is ~1.0–1.7x more expensive for the non-equidistant path depending on N (see the table below) — rarely a decisive factor, but the equidistant path is never slower.
* **Accuracy is usually the more important criterion.** If an axis is spaced by a known analytic rule (logarithmic, geometric, ...), you can instead interpolate in the transformed coordinate using the equidistant API — pass `a = log(x_min)`, `b = log(x_max)` and feed `log(x)` at query time. This is the re-scaling method of Habermann & Kindermann Sect. 2.3, and for a function that varies smoothly on that transformed scale (power laws, quantities spanning decades) it is typically ~10x more accurate than a genuine non-uniform spline in the raw coordinate, with a larger margin still on the gradient. Reach for the `*_nonuniform` pair when the grid is genuinely irregular and no such transform exists.
* The two coefficient conventions are **not** interchangeable — each coefficient tensor must be used with its own evaluator. The interpolants they represent agree to round-off on an equidistant grid.

#### Limitations:
* Evaluation outside the grid domain is undefined for both paths: the interval index is clamped, so an out-of-domain query silently extrapolates the boundary cubic piece and, further out, decays to 0. Restrict queries to `a <= x <= b` in the caller.
* **Accuracy is second order at the domain boundary, fourth order inside.** The natural end condition imposes `s'' = 0` at each face, which is generally false for the sampled function. Measured convergence for `f = Π sin(1.3 x_d)`:

  | region | fitted order |
  |---|---|
  | full domain (including boundary) | `h`<sup>2.00</sup> |
  | interior (25–75% of each axis) | `h`<sup>4.03</sup> |

  The defect is confined to a boundary layer and decays by a factor `2 − √3 ≈ 0.268` per knot inward. **Pad the grid a few knots beyond the region you actually query** — three to four extra knots per face cut the boundary error by two orders of magnitude and restore fourth-order accuracy throughout the queried region.

### Performance (v1.0.1 vs v0.1.2)

Benchmarked on 5D data with `n = [10, 10, 10, 10, 10]` (11 grid points per axis), CPU (WSL2), float64. All JIT timings are post-warmup averages over 1000 calls.

| Operation | v0.1.2 (old) | v1.0.1 (new) | Speedup |
|---|---|---|---|
| Coefficient computation | 96.6 s | 0.61 s | **158x** |
| JIT eval | 3.1 ms | 106 us | **30x** |
| JIT grad | 113.5 ms | 111 us | **1,022x** |
| JIT value_and_grad | 113.4 ms | 108 us | **1,046x** |

| Operation | v0.1.2 (old) | v1.0.1 (new) |
|---|---|---|
| Coefficient computation (peak memory) | 16.8 MB | 1.6 MB |

Key improvements:
* **Coefficient computation**: Separable tensor-product TDMA solver replaces dense `scipy.linalg.solve` — O(N·M<sup>N</sup>) vs O(M<sup>3N</sup>).
* **Evaluation / gradient**: Localized `dynamic_slice` extracts only 4<sup>N</sup> = 1,024 coefficients per query, instead of scanning all (n+3)<sup>5</sup> = 371,293 entries.

### Equidistant vs non-equidistant path (v1.1.0)

Post-warmup averages, JIT compilation excluded. Reproduce with `python benchmark_nonuniform.py`.

**Coefficient computation** (3D, non-uniform grid, varying grid size M per axis) — both paths are O(N·M<sup>N</sup>) with the same constant:

| M | tensor entries | equidistant | non-equidistant |
|---|---|---|---|
| 32 | 32,768 | 1.55 ms | 1.50 ms |
| 64 | 262,144 | 7.15 ms | 10.22 ms |
| 96 | 884,736 | 25.97 ms | 24.68 ms |
| 128 | 2,097,152 | 67.59 ms | 65.88 ms |

Fitted log–log slope: 2.73 (equidistant) and 2.69 (non-equidistant), consistent with the predicted M<sup>3</sup>.

**Evaluation**, per point, `vmap`-amortised over 200,000 points (single-point timings of a jitted function are dominated by ~100 us of Python dispatch overhead and are not a useful measure):

| N | 4<sup>N</sup> | equidistant | non-equidistant | ratio |
|---|---|---|---|---|
| 1 | 4 | 6.7 ns | 39.9 ns | 6.0 |
| 2 | 16 | 59.8 ns | 103.1 ns | 1.7 |
| 3 | 64 | 187 ns | 313 ns | 1.7 |
| 4 | 256 | 663 ns | 699 ns | 1.05 |
| 5 | 1024 | 3163 ns | 3340 ns | 1.06 |

Both scale as O(4<sup>N</sup>). The non-equidistant path pays a fixed extra cost per axis — de Boor's recursion instead of a direct cardinal-basis evaluation, and an O(log M) binary search instead of an O(1) division to locate the interval. That overhead dominates at N = 1 but is largely amortised by N ≥ 4. Memory use is identical: both store the same (M+2)<sup>N</sup> coefficient tensor.

### Repeated evaluation: NUTS forward models (v1.2.0)

When the spline is the forward model of a sampler such as NumPyro's NUTS, it is evaluated thousands of times with the same table. Three things then matter more than the cost of a single evaluation.

* **Unbatched single-point calls.** Since v1.2.0 the equidistant basis selects its pieces with `jnp.where` instead of `lax.cond`. A single-point `value_and_grad` inside a jitted loop went from 32 to 1.5 µs (N = 3) and from 57 to about 7 µs (N = 5) on a laptop CPU. In a NumPyro NUTS run with a 5-D table and 4 outputs, the time per gradient fell from 21.6 to 13.5 µs on CPU. Batched (`vmap`) evaluation was already free of the conditional. For such small single-point models the CPU is faster than the GPU (kernel launch latency).
* **Large tables inside `jax.jit`.** A closure from `make_interpolant` compiles the coefficient tensor into the program as a constant. For a 313 MB tensor this took 3.2 s of compilation and 626 MB of program text on a laptop CPU, against 0.64 s and 0.14 MB with `evaluate(a, b, n, c, x)` and `c` passed as an argument.
* **Axes evaluated only at fixed nodes.** `contract_axes` turns them into an output axis of a smaller spline.

Measured on a workload shaped like a particle-property retrieval. A 5-D table of shape 50 × 15 × 16 × 13 × 21 with 4 outputs is evaluated for three tables per gradient: values at 96 × 1155 points, and values plus the full Jacobian at 10 × 1155 points. Two axes vary with the parameters. Three axes (shape, two orientation angles) are evaluated at the same 1155 nodes every time. Value and gradient on an NVIDIA RTX A6000, float64, after compilation:

| Variant | time per gradient | compilation |
|---|---|---|
| four scalar interpolants per table (closures) | 144 ms | 38 s |
| one multi-output tensor, `evaluate` with `c` as operand | 122 ms | 10 s |
| `contract_axes` over the three fixed axes, then `evaluate` | **5.9 ms** | 6.7 s |

All three give the same loss to eleven significant digits. Building the contracted tables took 3.3 s on that GPU in all: for each of the three tables one value table and three derivative tables, twelve in total (392 MB). One contraction of a 176 MB table took 0.67 s on a laptop CPU. The derivation is in Section 11 of the [technical note](docs/theory_note.pdf).

### Practical limits in the number of dimensions

There is no hardcoded dimension limit, but three quantities grow with N:

| quantity | scaling |
|---|---|
| coefficient storage | (M+2)<sup>N</sup> doubles |
| coefficient computation | O(N·M<sup>N</sup>) |
| cost per evaluation | O(4<sup>N</sup>) |

Measured on this implementation at a fixed **M = 7 points per axis**, CPU, float64:

| N | grid samples | coefficients | compile | coef. time | per point |
|---|---|---|---|---|---|
| 3 | 343 | 0.01 MB | 0.19 s | 320 ms | 291 ns |
| 4 | 2,401 | 0.05 MB | 0.24 s | 401 ms | 1.5 us |
| 5 | 16,807 | 0.45 MB | 0.40 s | 563 ms | 3.5 us |
| 6 | 117,649 | 4.05 MB | 0.66 s | 805 ms | 11.2 us |
| 7 | 823,543 | 36.5 MB | 1.91 s | 882 ms | 54.4 us |
| 8 | 5,764,801 | 328 MB | **35.8 s** | 2,173 ms | 242 us |
| 9 | 40,353,607 | 2,956 MB | *not feasible* | | |

Compilation time degrades sharply at N = 8, where the fully unrolled 4<sup>8</sup> = 65,536-term contraction becomes hard for XLA to compile.

**Accuracy under a fixed data budget.** When each grid sample is an expensive computation, the binding constraint is the total budget B = M<sup>N</sup>, not M. Since h ~ B<sup>−1/N</sup>, the error scales as B<sup>−2/N</sup> over the full domain and B<sup>−4/N</sup> in the interior — the exponent is inversely proportional to N. At a fixed B ≈ 10<sup>5</sup> samples (full domain, `f = Π sin(1.3 x_d)`):

| N | M per axis | grid samples | max relative error |
|---|---|---|---|
| 1 | 100,000 | 100,000 | 3.5e-16 |
| 2 | 316 | 99,856 | 8.0e-07 |
| 3 | 46 | 97,336 | 3.7e-05 |
| 4 | 18 | 104,976 | 7.1e-04 |
| 5 | 10 | 100,000 | 2.2e-03 |
| 6 | 7 | 117,649 | 7.1e-03 |
| 7 | 5 | 78,125 | 1.8e-02 |

This is the curse of dimensionality, and it is a property of full tensor-product grids rather than of the algorithm.

**Recommendation:**

| N | verdict |
|---|---|
| ≤ 4 | unconstrained in every respect |
| **5–6** | **the intended operating range** — sub-15 us per query, megabyte-scale storage |
| 7 | feasible but marginal: a useful grid needs ~10<sup>6</sup> samples, and each query costs ~15x an N = 5 query |
| 8 | impractical — 36 s to compile and 328 MB of coefficients at only 7 points per axis |
| ≥ 9 | not feasible |

Note that storage couples N and M: at 21 points per axis the coefficient tensor already reaches 1.18 GB at N = 6, and 51 MB at N = 5. In practice, generating the look-up table is usually the binding constraint well before the interpolant is — at 11 points per axis, N = 5 needs 161,051 samples but N = 7 needs 19,487,171.

Beyond this range, keeping an interpolatory (unbiased) surrogate means abandoning the full tensor-product grid — a Smolyak sparse grid, for instance — or reducing the dimension of the parameter space first.

See Section 10 of [docs/theory_note.pdf](docs/theory_note.pdf) for the derivations.


<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- GETTING STARTED -->
## Getting Started

This is an example of how you use the modules on your local computer. The author tested the codes using Python 3.12.8 on Windows 11 machine and Python 3.12.9 on WSL (Ubuntu).

### Prerequisites
* An execution enviroment of Python >= 3.12 on Linux, MacOS, or WSL2 on Windows
* Installation of `jax` module, and optionally `ipykernel` module if you execute JupyterNotebook files.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### Installation
   ```sh
   git clone https://github.com/NobuhiroMoteki/NdimSpline_JAX.git
   ```
For a step-by-step environment setup on Windows (WSL2 + Ubuntu) and native Linux (Ubuntu) machines, see **[installation_guide.md](installation_guide.md)**.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### Usage
Here is the workflow for an example of 5-dimensional x-space (N=5):

1. Define the grid information and prepare observation data.

    ```py
    import numpy as np

    a = [0, 0, 0, 0, 0]       # lower bounds for each dimension
    b = [1, 2, 3, 4, 5]       # upper bounds for each dimension
    n = [10, 10, 10, 10, 10]  # number of grid intervals per dimension
    N = len(a)

    # Generate gridded data (replace with your own data in actual use)
    grids = [np.linspace(a[j], b[j], n[j] + 1) for j in range(N)]
    mesh = np.meshgrid(*grids, indexing="ij")
    y_data = np.ones_like(mesh[0])
    for j in range(N):
        y_data *= np.sin(mesh[j])
    ```

2. Compute spline coefficients and create the interpolant.

    ```py
    import jax.numpy as jnp
    from ndim_spline_jax import compute_coefs, make_interpolant

    c = compute_coefs(N, jnp.array(y_data))
    s = make_interpolant(a, b, n, c)
    ```

3. Evaluate, differentiate, and JIT-compile.

    ```py
    from jax import jit, grad, value_and_grad

    x = jnp.array([0.7, 1.0, 1.5, 2.0, 2.5])  # must satisfy a <= x <= b

    print(s(x))                      # evaluate
    print(grad(s)(x))                # gradient
    print(value_and_grad(s)(x))      # value and gradient

    s_jit = jit(s)                   # JIT-compiled (much faster after warm-up)
    print(s_jit(x))
    print(jit(grad(s))(x))
    print(jit(value_and_grad(s))(x))
    ```

For executing this example, just run the `caller.ipynb` on JupyterNotebook or execute the `caller.py` script.

### Usage (non-equidistant grid)

When the grid points on one or more axes are not equidistant, pass the coordinate arrays themselves instead of `(a, b, n)`:

```py
import numpy as np
import jax.numpy as jnp
from jax import jit, grad
from ndim_spline_jax import compute_coefs_nonuniform, make_interpolant_nonuniform

# One strictly increasing 1-D array per axis; spacing may vary freely.
grids = [
    np.array([0.0, 0.05, 0.15, 0.4, 1.0]),        # clustered near the lower end
    np.logspace(-1, 1, 12),                        # logarithmic
    np.linspace(0.0, 3.0, 9),                      # equidistant is also fine
]

mesh = np.meshgrid(*grids, indexing="ij")
y_data = np.sin(mesh[0]) * np.exp(-mesh[1]) * (1.0 + mesh[2] ** 2)

c = compute_coefs_nonuniform(grids, jnp.array(y_data))
s = make_interpolant_nonuniform(grids, c)

x = jnp.array([0.3, 2.0, 1.5])   # must lie within the grid on every axis

print(s(x))              # evaluate
print(grad(s)(x))        # gradient
print(jit(s)(x))         # JIT-compiled
```

The result matches `scipy.interpolate.CubicSpline(..., bc_type="natural")` to machine precision in 1-D, and reduces to the equidistant implementation when the grids happen to be uniform.

### Usage (multi-output, coefficients as operand, fixed axes)

```py
import numpy as np
import jax
import jax.numpy as jnp
from ndim_spline_jax import compute_coefs, evaluate, contract_axes

# 4-D grid (size, refractive index, shape, orientation) with 2 outputs per node
a = [0.0, 1.3, -1.0, 0.0]
b = [1.0, 1.7,  1.0, 1.0]
n = [20, 8, 10, 12]
grids = [np.linspace(a[d], b[d], n[d] + 1) for d in range(4)]
mesh = np.meshgrid(*grids, indexing="ij")
y_data = np.stack([np.sin(mesh[0] + mesh[2]) * mesh[1],
                   np.cos(mesh[0] * mesh[3]) + mesh[1]], axis=-1)   # shape: (21, 9, 11, 13, 2)

# 1. Multi-output: trailing axes of y_data are carried through
c = compute_coefs(4, jnp.asarray(y_data))         # shape: (23, 11, 13, 15, 2)

# 2. Coefficients as a runtime operand: pass c into the jitted function
f = jax.jit(lambda x, c: evaluate(a, b, n, c, x))
x = jnp.array([0.4, 1.5, 0.2, 0.7])
print(f(x, c))                                    # shape: (2,)
print(jax.jacfwd(f)(x, c))                        # shape: (2, 4)

# 3. Axes 2 and 3 are only ever evaluated at fixed quadrature nodes
nodes = np.stack(np.meshgrid(np.linspace(-0.9, 0.9, 7), np.linspace(0.05, 0.95, 5),
                             indexing="ij"), axis=-1).reshape(-1, 2)   # shape: (35, 2)
a_r, b_r, n_r, c_r = contract_axes(a, b, n, c, axes=(2, 3), points=nodes)
_, _, _, c_r_d2 = contract_axes(a, b, n, c, axes=(2, 3), points=nodes, deriv=(1, 0))

g = jax.jit(lambda xr, c_r: evaluate(a_r, b_r, n_r, c_r, xr))
xr = jnp.array([0.4, 1.5])                        # free coordinates (size, index)
vals = g(xr, c_r)                                 # shape: (35, 2) = s at all 35 nodes
dvals = g(xr, c_r_d2)                             # shape: (35, 2) = ds/dx_2 at the nodes
print(vals.shape, dvals.shape)
# vals[p] equals evaluate(a, b, n, c, x) at x = (xr, nodes[p]) to round-off
```

The non-equidistant path works the same way: `compute_coefs_nonuniform(grids, y_data)` accepts trailing output axes, `evaluate_nonuniform(grids, c, x)` takes `c` as an argument, and `contract_axes_nonuniform(grids, c, axes, points, deriv)` returns `(grids_r, c_r)`.

<p align="right">(<a href="#readme-top">back to top</a>)</p>


## Technical Note

For a detailed description of the mathematical theory (B-spline formulation, tridiagonal system, Kronecker factorization, localized evaluation) and the mapping to the implementation, see **[docs/theory_note.pdf](docs/theory_note.pdf)** (source: [docs/theory_note.tex](docs/theory_note.tex)). Section 9 derives the non-equidistant extension: clamped knot vector, Cox–de Boor recursion, closed-form collocation entries, and the natural end conditions. Section 11 covers multi-output evaluation and the pre-contraction of fixed axes.


## Supplemental materials
The `./jupyter_notebooks` subfolder contains `.ipynb` files scripting the individual dimensional cases. These files would help user's understandings or customizations.


## Reference

* **Maths of multidimensional natural-cubic spline interpolation:** Habermann and Kindermann 2007, Multidimensional Spline Interpolation: Theory
and Applications, DOI: 10.1007/s10614-007-9092-4.
* **Non-uniform B-splines and the evaluation recursion:** C. de Boor, *A Practical Guide to Splines*, revised ed., Springer 2001.
* **Google/JAX reference documentation:** https://jax.readthedocs.io/en/latest/
* **An introduction of Google/JAX for scientists (in Japanese):** https://github.com/HajimeKawahara/playjax


## License

Distributed under the MIT License. See `LICENSE.txt` for more information.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Contact
Nobuhiro Moteki - nobuhiro.moteki@gmail.com

<p align="right">(<a href="#readme-top">back to top</a>)</p>



<!-- ACKNOWLEDGMENTS -->
## Acknowledgments
This code-development project was conceived and proceeded in a part of the N.Moteki's research on atmospheric chemical composition in the NOAA Earth System Science Laboratory, supported by a fund JSPS KAKENIHI 19KK0289.

<p align="right">(<a href="#readme-top">back to top</a>)</p>
