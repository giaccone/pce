"""
04 - PCE as a surrogate model vs Monte Carlo
============================================

Once the coefficients are known, PolyChaos.evaluate() gives a cheap
approximation of the model. Here the output distribution obtained by
sampling the surrogate is compared with a Monte Carlo simulation of the
true model.

Figures are saved in examples/output/.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from pce import PolyChaos

out_dir = Path(__file__).parent / 'output'
out_dir.mkdir(exist_ok=True)


def model(x):
    return np.exp(0.3 * x[:, 0]) * np.cos(x[:, 1]) + x[:, 1]**2


distrib = ['N', 'U']
param = [[0, 1], [-1, 2]]

# PCE (only a few model evaluations are needed)
p = PolyChaos(order=6, distrib=distrib, param=param)
p.spectral_projection(model, level=6)
p.norm_fit()
n_model_pce = p.grid.unique_x.shape[0]

# random samples of the inputs
rng = np.random.default_rng(0)
n = 100_000
x = np.column_stack([rng.normal(param[0][0], param[0][1], n),
                     rng.uniform(param[1][0], param[1][1], n)])

y_mc = model(x)            # Monte Carlo on the true model
y_pce = p.evaluate(x)      # same samples on the surrogate

print(f"\nmodel evaluations: PCE = {n_model_pce}, Monte Carlo = {n}")
print(f"mean     : PCE = {p.mu:.4f}   MC = {y_mc.mean():.4f}")
print(f"std. dev.: PCE = {p.sigma:.4f}   MC = {y_mc.std():.4f}")
print(f"max |model - surrogate| on the samples: {np.max(np.abs(y_mc - y_pce)):.2e}")

# histogram
fig = plt.figure()
bins = np.linspace(min(y_mc.min(), y_pce.min()), max(y_mc.max(), y_pce.max()), 80)
plt.hist(y_mc, bins=bins, density=True, alpha=0.5, label='Monte Carlo (model)')
plt.hist(y_pce, bins=bins, density=True, histtype='step', linewidth=2, label='PCE surrogate')
plt.xlabel('y')
plt.ylabel('probability density')
plt.legend()
plt.grid()
plt.tight_layout()
fig.savefig(out_dir / '04_histogram.png', dpi=150)
print(f"figure saved in {out_dir / '04_histogram.png'}")
plt.show()
