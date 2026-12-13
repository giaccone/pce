"""
05 - External evaluation, step 1 (uncertainty analyst)
======================================================

Generate the Smolyak sparse grid and save it to file. The file is then
handed to whoever runs the model (possibly in another environment).
"""
from pce import PolyChaos
from common import ORDER, LEVEL, DISTRIB, PARAM, OUT_DIR, GRID_FILE

OUT_DIR.mkdir(exist_ok=True)

p = PolyChaos(ORDER, DISTRIB, PARAM)
unique_x = p.export_grid(LEVEL, grid_file=GRID_FILE)

print(f"\nthe model has to be evaluated at {unique_x.shape[0]} points "
      f"(array 'unique_x' in {GRID_FILE.name}, shape {unique_x.shape})")
