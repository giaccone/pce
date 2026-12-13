"""
Definition of the uncertain inputs, shared by step1 and step3.

Both steps must use exactly the same PolyChaos settings: import_evaluations
checks that distrib, param and level match those stored in the grid file.
"""
from pathlib import Path

ORDER = 4
LEVEL = 5
DISTRIB = ['U', 'N', 'U']
PARAM = [[0.8, 1.2], [5.0, 0.5], [-1.0, 1.0]]

OUT_DIR = Path(__file__).parent / 'output'
GRID_FILE = OUT_DIR / 'pce_grid.npz'
Y_FILE = OUT_DIR / 'yval.npz'
