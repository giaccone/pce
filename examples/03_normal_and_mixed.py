"""
03 - Normal and mixed input distributions
=========================================

Each uncertain variable has its own distribution:
    'U' -> uniform, param = [lower bound, upper bound]  (Legendre polynomials)
    'N' -> normal,  param = [mean, standard deviation]  (Hermite polynomials)

Model: y = x1 * x2 + x3, with
    x1 ~ N(10, 1),  x2 ~ U(0.5, 1.5),  x3 ~ N(0, 2)
Exact values:
    mu       = E[x1]*E[x2] = 10
    Var[y]   = E[x1^2]E[x2^2] - (E[x1]E[x2])^2 + Var[x3]
"""
import numpy as np
from pce import PolyChaos


def model(x):
    return x[:, 0] * x[:, 1] + x[:, 2]


distrib = ['N', 'U', 'N']
param = [[10, 1], [0.5, 1.5], [0, 2]]

p = PolyChaos(order=2, distrib=distrib, param=param)
p.spectral_projection(model, level=3)
p.norm_fit()

E_x1_2 = 10**2 + 1**2             # E[x1^2]
E_x2_2 = 1**2 + 1**2 / 12         # E[x2^2] (uniform of width 1)
var_exact = E_x1_2 * E_x2_2 - 10**2 + 2**2

print(f"\nmean     : PCE = {p.mu:.6f}   exact = {10:.6f}")
print(f"std. dev.: PCE = {p.sigma:.6f}   exact = {np.sqrt(var_exact):.6f}")

S = p.sobol([[1], [2], [3], [1, 2]])
print("\nSobol' indices  S1, S2, S3, S12:", np.round(S, 4))
