"""
01 - Quickstart
===============

Minimal workflow of the pce module:

    PolyChaos -> spectral_projection -> norm_fit -> evaluate

Model: y = x1**2 + 3*x2, with x1 ~ U(1, 3) and x2 ~ U(-1, 1).
For this model the exact mean and standard deviation are known:
    mu    = E[x1**2] = 13/3
    sigma = sqrt(Var[x1**2] + 9*Var[x2]) = sqrt(121/5 - (13/3)**2 + 3)
"""
import numpy as np
from pce import PolyChaos


def model(x):
    """x has shape (n_points, 2): one row per point, one column per variable."""
    return x[:, 0]**2 + 3 * x[:, 1]


# uncertain inputs
# ----------------
# 'U' = uniform, param = [lower bound, upper bound]
distrib = ['U', 'U']
param = [[1, 3], [-1, 1]]

# PCE of order 2 (enough to represent the model exactly)
p = PolyChaos(order=2, distrib=distrib, param=param)
print(repr(p))

# compute the PCE coefficients (Smolyak sparse grid of level 3)
p.spectral_projection(model, level=3)
print(p)

# mean and standard deviation
p.norm_fit()
mu_exact = 13 / 3
sigma_exact = np.sqrt((121 / 5 - (13 / 3)**2) + 3)
print(f"mean     : PCE = {p.mu:.6f}   exact = {mu_exact:.6f}")
print(f"std. dev.: PCE = {p.sigma:.6f}   exact = {sigma_exact:.6f}")

# the PCE is also a cheap surrogate of the model
x_test = np.array([[1.5, 0.2], [2.7, -0.8]])
print("model    :", model(x_test))
print("surrogate:", p.evaluate(x_test))
