# 05 - Function evaluated outside Python

In many applications the model is an external code (FEM solver, circuit
simulator, MATLAB script, ...) or is run by a different person. The PCE
workflow is then split in three steps:

| step | who | script | input | output |
|------|-----|--------|-------|--------|
| 1 | uncertainty analyst | `step1_export_grid.py` | – | `pce_grid.npz` |
| 2 | model owner | `step2_external_model.py` | `pce_grid.npz` | `yval.npz` |
| 3 | uncertainty analyst | `step3_import_analyze.py` | `pce_grid.npz`, `yval.npz` | statistics, Sobol' indices |
| 4 | *(check)* | `step4_compare_direct.py` | `pce_grid.npz`, `yval.npz` | comparison with the direct `spectral_projection` |

Run them in order from this folder:

```bash
python step1_export_grid.py
python step2_external_model.py
python step3_import_analyze.py
python step4_compare_direct.py   # optional check
```

The model is defined in `model.py` and depends only on NumPy. Step 4 is
not part of the real workflow: it runs the same analysis directly with
`spectral_projection` and verifies that the results coincide with those
of the export/import workflow (in a real case the model is usually not
available in Python).

Steps 1 and 3 share the same settings (`common.py`). If order of the
points, `distrib`, `param` or `level` do not match, `import_evaluations`
raises a `ValueError`.

## File formats

Both files are NumPy `.npz` archives (a zip of `.npy` arrays), values in
double precision.

**`pce_grid.npz`** (written by `PolyChaos.export_grid`)

| key | content |
|-----|---------|
| `unique_x` | points where the model must be evaluated, shape `(n_points, dim)`, global coordinates |
| `x`, `eps`, `weight`, `inverse_index` | full sparse grid, used internally |
| `dim`, `distrib`, `param`, `level`, `format_version` | metadata for consistency checks |

The model owner only needs `unique_x`.

**`yval.npz`** (written by the model owner)

| key | content |
|-----|---------|
| `y` | model output, first axis of length `n_points`, **same row order as `unique_x`** |
| `x` | *(optional, recommended)* the points actually used; checked against `unique_x` |

## Reading/writing `.npz` outside Python

* **MATLAB**: [npy-matlab](https://github.com/kwikteam/npy-matlab) (`readNPY`/`writeNPY`); unzip the `.npz` to get the `.npy` files.
* **C/C++**: [cnpy](https://github.com/rogersce/cnpy)
* **Julia**: [NPZ.jl](https://github.com/fhs/NPZ.jl)
* **R**: [RcppCNpy](https://cran.r-project.org/package=RcppCNpy)

If the external tool can only write `.npy` files, a `yval.npz` can be
built with a single line of Python: `np.savez('yval.npz', y=np.load('y.npy'))`.
