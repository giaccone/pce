"""
02 - Global sensitivity analysis with Sobol' indices
====================================================

Ishigami function, a classic benchmark for sensitivity analysis:

    y = sin(x1) + a*sin(x2)**2 + b*x3**4*sin(x1),   xi ~ U(-pi, pi)

Its Sobol' indices are known in closed form, so they can be used to
check the PCE results.
"""
import numpy as np
from pce import PolyChaos

a, b = 7, 0.1


def ishigami(x):
    return np.sin(x[:, 0]) + a * np.sin(x[:, 1])**2 + b * x[:, 2]**4 * np.sin(x[:, 0])


# analytical values
# -----------------
V1 = 0.5 * (1 + b * np.pi**4 / 5)**2
V2 = a**2 / 8
V13 = 8 * b**2 * np.pi**8 / 225
V = V1 + V2 + V13
exact = {'S1': V1 / V, 'S2': V2 / V, 'S3': 0.0, 'S13': V13 / V}

# PCE
# ---
distrib = ['U', 'U', 'U']
param = [[-np.pi, np.pi]] * 3
p = PolyChaos(order=10, distrib=distrib, param=param)
p.spectral_projection(ishigami, level=10)

# norm_fit must be called before sobol
p.norm_fit()
print(f"\nmean = {p.mu:.4f} (exact {a / 2:.4f}),  std = {p.sigma:.4f} (exact {np.sqrt(V):.4f})\n")

# Sobol' indices: variables are numbered from 1
#   [1]    -> first order index of x1
#   [1, 3] -> second order index of the interaction x1-x3
labels = ['S1', 'S2', 'S3', 'S13']
S = p.sobol([[1], [2], [3], [1, 3]])

print(f"{'index':>6} {'PCE':>9} {'exact':>9}")
for lab, s in zip(labels, S):
    print(f"{lab:>6} {s:9.4f} {exact[lab]:9.4f}")
