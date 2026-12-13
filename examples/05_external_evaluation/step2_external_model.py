"""
05 - External evaluation, step 2 (model owner)
==============================================

This step stands for the external computation. It does NOT use the pce
module: it only reads the points, evaluates the model and writes the
results. The same can be done in any language able to read .npy/.npz
files (see README.md in this folder).

Input : pce_grid.npz -> 'unique_x', shape (n_points, dim), float64
Output: yval.npz     -> 'y' (n_points,) and, recommended, 'x' = unique_x
"""
import numpy as np
from common import GRID_FILE, Y_FILE
from model import model


with np.load(GRID_FILE) as grid:
    unique_x = grid['unique_x']

y = model(unique_x)

# saving also the points lets import_evaluations check that the order is preserved
np.savez(Y_FILE, y=y, x=unique_x)
print(f"{y.shape[0]} evaluations saved in {Y_FILE.name}")
