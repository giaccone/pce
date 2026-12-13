# Examples

Self-contained scripts showing how to use the `pce` module. Install the
package first (`pip install pce`, or `pip install -e .` from the root of
the repository), then run each script from this folder, e.g.
`python 01_quickstart.py`.

| example | what it shows |
|---------|---------------|
| `01_quickstart.py` | minimal workflow: `PolyChaos` → `spectral_projection` → `norm_fit` → `evaluate`, checked against exact mean and standard deviation |
| `02_ishigami_sobol.py` | global sensitivity analysis: Sobol' indices of the Ishigami function compared with their analytical values |
| `03_normal_and_mixed.py` | normal (`'N'`) and mixed uniform/normal inputs, meaning of `param` |
| `04_surrogate_vs_montecarlo.py` | the PCE as a surrogate model, compared with Monte Carlo on the true model |
| `05_external_evaluation/` | model evaluated outside Python: `export_grid` → external computation → `import_evaluations`, with a final check against the direct `spectral_projection` |

## Input distributions

| `distrib` | distribution | `param` | polynomial basis |
|-----------|--------------|---------|------------------|
| `'U'` | uniform | `[lower bound, upper bound]` | Legendre |
| `'N'` | normal | `[mean, standard deviation]` | Hermite |

## The model function

`spectral_projection(fun, level)` calls `fun` once with all the grid
points: `fun` receives an array of shape `(n_points, dim)` (one row per
point, one column per variable, in physical units) and must return an
array whose first axis has length `n_points`.

Generated files (grids, evaluations, figures) are written in `output/`
subfolders, which are ignored by git.
