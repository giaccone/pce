# pce

`pce` is a Python implementation of the **Polynomial Chaos Expansion** (PCE)
method for **uncertainty quantification**: given a model whose inputs are
uncertain, it estimates the statistics of the output and its sensitivity to
each input, using a small number of model evaluations.

More comprehensive tools on the same subject exist (e.g.
[Chaospy](https://github.com/jonathf/chaospy)). This module was born during a
self-learning activity of the author and is kept small and easy to read.

**Features**

* uncertain inputs with **uniform** or **normal** distribution (Legendre and
  Hermite polynomial bases), also mixed
* PCE coefficients computed by **spectral projection** on a **Smolyak sparse
  grid** (Clenshaw-Curtis nodes), in parallel
* **mean** and **standard deviation** of the output
* global sensitivity analysis with **Sobol' indices** of any order
* the PCE as a cheap **surrogate model** of the original one
* **external evaluation**: the grid can be exported to file, the model run
  outside Python (or by someone else), and the results imported back

---

## Contents

1. Installation
2. Quick start
3. User guide
4. API reference
5. Examples
6. How to cite
7. What's new
8. License

---

## 1. Installation

From the Python Package Index:

```bash
pip install pce
```

From source (e.g. to run the examples or modify the code):

```bash
git clone https://github.com/giaccone/pce.git
cd pce
pip install -e .
```

Requirements: Python 3, `numpy`, `scipy`, `matplotlib`, `joblib` (installed
automatically by `pip`).

---

## 2. Quick start

```python
import numpy as np
from pce import PolyChaos

# model: one row of x = one set of input values
def model(x):
    return x[:, 0]**2 + 3 * x[:, 1]

# two uniform inputs: x1 ~ U(1, 3), x2 ~ U(-1, 1)
p = PolyChaos(order=2, distrib=['U', 'U'], param=[[1, 3], [-1, 1]])

p.spectral_projection(model, level=2)   # PCE coefficients
p.norm_fit()                            # mean and standard deviation
print(p.mu, p.sigma)                    # 4.3333  2.9021

print(p.sobol([[1], [2]]))              # first order Sobol' indices
print(p.evaluate(np.array([[2.0, 0.5]])))   # surrogate model -> [5.5]
```

---

## 3. User guide

### 3.1 Uncertain inputs

A `PolyChaos` object is created by giving the expansion order and, for each
uncertain input, its distribution and parameters:

```python
p = PolyChaos(order, distrib, param)
```

| `distrib` | distribution | `param` | polynomial basis |
|-----------|--------------|---------|------------------|
| `'U'` | uniform | `[lower bound, upper bound]` | Legendre |
| `'N'` | normal | `[mean, standard deviation]` | Hermite |

`distrib` and `param` are lists with one entry per input (case insensitive),
e.g. `distrib=['N', 'U']`, `param=[[10, 1], [0.5, 1.5]]`. The number of inputs
is the dimension `p.dim`; the number of terms of the expansion is `p.nt`.

### 3.2 The model function

The model is a Python function that receives **all the points at once**:

* input: array of shape `(n_points, dim)`, one row per point, one column per
  input, in physical units (the same units used in `param`)
* output: array whose first axis has length `n_points`

```python
def model(x):
    return x[:, 0] * x[:, 1]**2 + np.sin(np.pi * x[:, 2])
```

If the model can only process one point at a time, wrap it with a loop:
`return np.array([my_model(*row) for row in x])`.

### 3.3 Computing the coefficients

```python
p.spectral_projection(model, level)
```

The model is evaluated on a Smolyak sparse grid; `level` sets the accuracy of
the integration and the number of model evaluations
(`p.grid.unique_x.shape[0]`).

**Choosing `order` and `level`**

* `level = order` integrates exactly any model that is a polynomial of degree
  up to `order`: it is the natural starting point.
* For non-polynomial models, increase `order` and `level` together until the
  results of interest (mean, standard deviation, Sobol' indices) stop changing.
* The number of evaluations grows quickly with `level` and with the number of
  inputs. For example, with uniform inputs:

| inputs | level 2 | level 4 | level 6 |
|--------|---------|---------|---------|
| 2 | 13 | 73 | 391 |
| 3 | 25 | 189 | 1304 |
| 4 | 41 | 417 | 3469 |

The coefficients are stored in `p.coeff` (computed in parallel with
`joblib`). Progress messages can be disabled with `verbose='n'`.

### 3.4 Mean and standard deviation

```python
p.norm_fit()               # sets p.mu and p.sigma
fig = p.norm_fit(plot='y') # also plots the normal distribution with mu and sigma
```

Mean and standard deviation are computed exactly from the coefficients; the
plot is just a normal approximation of the output. To see the actual
distribution of the output, sample the surrogate model (section 3.6).

### 3.5 Sensitivity analysis (Sobol' indices)

`norm_fit()` must be called first. Inputs are numbered **from 1**:

```python
p.sobol([1])                    # S1: first order index of input 1
p.sobol([1, 3])                 # S13: interaction between inputs 1 and 3
p.sobol([[1], [2], [3], [1, 3]])  # several indices at once -> list
```

Each index is the fraction of the output variance due to that input (or
interaction) alone; the sum of all indices of all orders is 1.

### 3.6 Surrogate model

Once the coefficients are known, the PCE is a polynomial approximation of the
model that is very cheap to evaluate:

```python
# e.g. inputs x1 ~ N(10, 1), x2 ~ U(0.5, 1.5)
rng = np.random.default_rng()
x = np.column_stack([rng.normal(10, 1, 100_000), rng.uniform(0.5, 1.5, 100_000)])
y = p.evaluate(x)     # x in physical units, shape (n_points, dim)
```

This is useful, for example, to build histograms or to compute probabilities
of the output with Monte Carlo sampling at almost no cost.

### 3.7 Model evaluated outside Python

When the model is an external code (FEM solver, circuit simulator, MATLAB,
...) or is run by another person, the workflow is split in three steps:

```python
# 1. uncertainty analyst: create and export the grid
p = PolyChaos(order, distrib, param)
x = p.export_grid(level, grid_file='pce_grid.npz')

# 2. model owner (any language): read 'unique_x' from pce_grid.npz,
#    run the model and save the results, e.g. in Python:
#    np.savez('yval.npz', y=y, x=unique_x)

# 3. uncertainty analyst: import the results and go on as usual
p = PolyChaos(order, distrib, param)
p.import_evaluations('yval.npz', grid_file='pce_grid.npz', level=level)
p.norm_fit()
```

* `pce_grid.npz` contains the points to be evaluated (`unique_x`, shape
  `(n_points, dim)`, double precision) plus the data needed to check
  consistency.
* `yval.npz` must contain `y`, with the **same row order as `unique_x`**. If
  it also contains `x`, the points are checked against the grid.
* `import_evaluations` raises a `ValueError` if `distrib`, `param`, `level`,
  the number of values or the order of the points do not match.

`.npz` files are zip archives of `.npy` arrays and can be read and written
outside Python (e.g. with
[npy-matlab](https://github.com/kwikteam/npy-matlab) in MATLAB). See
[examples/05_external_evaluation](https://github.com/giaccone/pce/tree/master/examples/05_external_evaluation) for a
complete case, including a comparison with the direct computation.

---

## 4. API reference

`PolyChaos(order, distrib, param)`

| method | description |
|--------|-------------|
| `spectral_projection(fun, level, verbose='y')` | evaluate `fun` on the sparse grid and compute the coefficients |
| `export_grid(level, grid_file='pce_grid.npz', verbose='y')` | create the sparse grid and save it to file; returns the points to evaluate |
| `import_evaluations(y_file, grid_file='pce_grid.npz', level=None, verbose='y')` | load grid and external evaluations, check them and compute the coefficients |
| `norm_fit(plot='n')` | compute `mu` and `sigma`; with `plot='y'` returns a figure |
| `sobol(index)` | Sobol' index (or list of indices); requires `norm_fit()` |
| `evaluate(points)` | evaluate the PCE (surrogate model) at `points` |

| attribute | description |
|-----------|-------------|
| `dim`, `order`, `distrib`, `param` | definition of the expansion |
| `nt` | number of terms of the expansion |
| `multi_index` | multi-indices of the polynomial basis, shape `(nt, dim)` |
| `coeff` | PCE coefficients, shape `(nt,)` |
| `grid` | sparse grid (`grid.unique_x`: points where the model is evaluated) |
| `level` | level of the sparse grid |
| `mu`, `sigma` | mean and standard deviation (after `norm_fit()`) |

The docstrings of each method give further details (`help(PolyChaos.sobol)`).

---

## 5. Examples

The [examples](https://github.com/giaccone/pce/tree/master/examples) folder of the GitHub repository contains
self-contained scripts:

| example | content |
|---------|---------|
| `01_quickstart.py` | minimal workflow, checked against exact results |
| `02_ishigami_sobol.py` | Sobol' indices of the Ishigami function vs analytical values |
| `03_normal_and_mixed.py` | normal and mixed uniform/normal inputs |
| `04_surrogate_vs_montecarlo.py` | surrogate model vs Monte Carlo on the true model |
| `05_external_evaluation/` | export grid → external computation → import, and comparison with the direct computation |

---

## 6. How to cite

If you use this module you should consider citing the following papers:

[1] Luca Giaccone, *"Uncertainty quantification in the assessment of human
exposure to pulsed or multi-frequency fields"*, Physics in Medicine & Biology,
[10.1088/1361-6560/acc924](https://doi.org/10.1088/1361-6560/acc924)

[2] Giaccone, L.; Lazzeroni, P.; Repetto, M. Uncertainty Quantification in
Energy Management Procedures. Electronics 2020, 9, 1471.
[10.3390/electronics9091471](https://doi.org/10.3390/electronics9091471)

In [1] `pce` is used to estimate the uncertainty associated with methods for
the assessment of pulsed magnetic or electric fields; the codes of the paper
are available at
[github.com/giaccone/wpm_uncertainty](https://github.com/giaccone/wpm_uncertainty).
In [2] `pce` is used to estimate uncertainties in energy management
procedures; the codes are available at
[github.com/giaccone/cogen_eval](https://github.com/giaccone/cogen_eval).

---

## 7. What's new

**0.2.1**
* README rewritten as a user guide
* new `examples` folder

**0.2.0**
* new `export_grid` and `import_evaluations` methods: the model can be
  evaluated outside Python, grid files are `.npz` (no pickle) with
  consistency checks
* compatibility with NumPy ≥ 2.0

---

## 8. License

MIT License, see [LICENSE](https://github.com/giaccone/pce/blob/master/LICENSE).
