"""
05 - External evaluation, step 4 (check)
========================================

Same analysis done directly with spectral_projection, i.e. without
export/import, and compared with the results of step 3.
The two workflows use the same grid, so the results must coincide.

Run it after steps 1 and 2.
"""
import numpy as np
from pce import PolyChaos
from common import ORDER, LEVEL, DISTRIB, PARAM, GRID_FILE, Y_FILE
from model import model

index = [[1], [2], [3]]

# workflow with export/import (as in step 3)
# ------------------------------------------
print("export/import workflow:")
p_ext = PolyChaos(ORDER, DISTRIB, PARAM)
p_ext.import_evaluations(Y_FILE, grid_file=GRID_FILE, level=LEVEL)
p_ext.norm_fit()
S_ext = p_ext.sobol(index)

# direct workflow
# ---------------
print("\ndirect workflow:")
p_dir = PolyChaos(ORDER, DISTRIB, PARAM)
p_dir.spectral_projection(model, LEVEL)
p_dir.norm_fit()
S_dir = p_dir.sobol(index)

# comparison
# ----------
rows = [('mean', p_ext.mu, p_dir.mu), ('std', p_ext.sigma, p_dir.sigma)]
rows += [(f"S{i[0]}", se, sd) for i, se, sd in zip(index, S_ext, S_dir)]

print(f"\n{'':>6} {'export/import':>15} {'direct':>15} {'abs. diff':>10}")
for name, a, b in rows:
    print(f"{name:>6} {a:15.10f} {b:15.10f} {abs(a - b):10.1e}")

max_diff = np.max(np.abs(p_ext.coeff - p_dir.coeff))
print(f"\nmax |coefficient difference| = {max_diff:.1e}")
if np.allclose(p_ext.coeff, p_dir.coeff, rtol=1e-12, atol=1e-12):
    print("OK: the two workflows give the same PCE")
else:
    print("WARNING: the two workflows give different PCE coefficients")
