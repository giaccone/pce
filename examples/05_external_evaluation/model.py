"""
The model to be analyzed: a stand-in for an expensive external simulation.

It is used by step2 (external evaluation) and by step4 (direct computation
for comparison). It only depends on NumPy.
"""
import numpy as np


def model(x):
    """x has shape (n_points, dim): one row = one set of input values."""
    return x[:, 0] * x[:, 1]**2 + np.sin(np.pi * x[:, 2])
