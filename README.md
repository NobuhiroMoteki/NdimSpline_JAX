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

v1.1.0 &nbsp;&middot;&nbsp; Last updated: 2026-08-17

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
* Works for any number of dimensions N (no hardcoded dimension limit).
* Both interpolants also support batched evaluation through `jax.vmap`, and second derivatives through `jax.hessian`.

#### Choosing between the two:
* If every axis is equidistant, either pair works; `compute_coefs` / `make_interpolant` is the simpler API since it only needs `(a, b, n)`.
* Otherwise use the `*_nonuniform` pair. Grid spacing may vary freely both within and between axes; the only requirements are that each axis is strictly increasing and has at least 3 points.
* Coefficient computation costs the same for both. Per-point evaluation is ~1.0–1.7x more expensive for the non-equidistant path depending on N (see the table below) — rarely a decisive factor, but the equidistant path is never slower.
* **Accuracy is usually the more important criterion.** If an axis is spaced by a known analytic rule (logarithmic, geometric, ...), you can instead interpolate in the transformed coordinate using the equidistant API — pass `a = log(x_min)`, `b = log(x_max)` and feed `log(x)` at query time. This is the re-scaling method of Habermann & Kindermann Sect. 2.3, and for a function that varies smoothly on that transformed scale (power laws, quantities spanning decades) it is typically ~10x more accurate than a genuine non-uniform spline in the raw coordinate, with a larger margin still on the gradient. Reach for the `*_nonuniform` pair when the grid is genuinely irregular and no such transform exists.
* The two coefficient conventions are **not** interchangeable — each coefficient tensor must be used with its own evaluator. The interpolants they represent agree to round-off on an equidistant grid.

#### Limitations:
* Evaluation outside the grid domain is undefined for both paths: the interval index is clamped, so an out-of-domain query silently extrapolates the boundary cubic piece and, further out, decays to 0. Restrict queries to `a <= x <= b` in the caller.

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

<p align="right">(<a href="#readme-top">back to top</a>)</p>


## Technical Note

For a detailed description of the mathematical theory (B-spline formulation, tridiagonal system, Kronecker factorization, localized evaluation) and the mapping to the implementation, see **[docs/theory_note.pdf](docs/theory_note.pdf)** (source: [docs/theory_note.tex](docs/theory_note.tex)). Section 9 derives the non-equidistant extension: clamped knot vector, Cox–de Boor recursion, closed-form collocation entries, and the natural end conditions.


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
