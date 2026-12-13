"""
05 - External evaluation, step 3 (uncertainty analyst)
======================================================

Load the grid and the external evaluations, compute the PCE coefficients
and perform the uncertainty and sensitivity analysis.
"""
from pce import PolyChaos
from common import ORDER, LEVEL, DISTRIB, PARAM, GRID_FILE, Y_FILE

p = PolyChaos(ORDER, DISTRIB, PARAM)
p.import_evaluations(Y_FILE, grid_file=GRID_FILE, level=LEVEL)

p.norm_fit()
print(f"\nmean = {p.mu:.4f},  std = {p.sigma:.4f}")

S = p.sobol([[1], [2], [3]])
print("first order Sobol' indices S1, S2, S3:", [round(float(s), 4) for s in S])
