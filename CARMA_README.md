# CARMA(p,q) Noise Fitting for Pulsar Timing

A module for fitting true Continuous AutoRegressive Moving-Average (CARMA) processes to pulsar timing residuals using the `tinygp` quasisep kernel backend and a Laplace approximation.

## Overview

The `carma_pulsar/` module implements physically-interpretable stochastic differential equation (SDE) noise models as an alternative to the standard Fourier/power-law approach. It lives alongside the existing `laplace_pulsar/` module and uses the same Laplace fit infrastructure.

**Key advantages over Fourier:**
- Compact parameterisation (3–7 parameters vs. 62 Fourier amplitudes)
- Physical interpretability: relaxation times, oscillation frequencies, quality factors
- Exact SDE covariance — not a discrete Fourier approximation
- Supports BIC-based model order selection

## Supported Models

| (p, q) | Parameters | Description |
|--------|-----------|-------------|
| (1, 0) | 2 | OU / CAR(1) — pure red noise exponential decay |
| (2, 0) | 3 | CAR(2) — single damped oscillator, no MA |
| (2, 1) | 4 | CARMA(2,1) — damped oscillator with MA shaping |
| (3, 1) | 6 | Two oscillators + 1 MA — OU + oscillator composite |
| (3, 2) | 7 | Two oscillators + 2 MA |
| (4, 2) | 7 | Two oscillators + 2 MA (fully even-order) |
| (4, 3) | 8 | Two oscillators + 3 MA |

## Parameter Layout

### p=1 (OU/Exp kernel)
```
[log10_tau_frac,  log10_sigma]
```

### p=2
```
[log10_tau_1, log_Q_1,  (ma_1..q),  log10_sigma]
```

### p=3, 4 (two complex-conjugate pairs)
```
[log10_tau_1, log_Q_1,  log10_tau_2, log_Q_2,  (ma_1..q),  log10_sigma]
```

**All tau values are parameterised as `log10(tau / T_span)`** (dimensionless fraction), bounded to `[-2, +0.7]` → `tau ∈ [0.01·T_span, 5·T_span]`.  
Q (quality factor) is `log_Q`, bounded `[-0.5, 4.0]` → `Q ∈ [0.6, 55]`.

## Quick Start

```python
import sys
sys.path.insert(0, '/home/mattm/soft/discovery/src')
sys.path.insert(0, '/home/mattm/projects/GP_predict')

import jax
jax.config.update('jax_enable_x64', True)

import numpy as np
import discovery as ds
from carma_pulsar import model_carma, carma_laplace_fit, extract_ar_roots, print_roots

# Load pulsar
psr = ds.Pulsar('/home/mattm/soft/discovery/data/v1p1_de440_pint_bipm2019-B1855+09.feather')
toas_s    = np.array(psr.toas) * 86400.0   # days -> seconds
residuals = np.array(psr.residuals)
toaerrs   = np.array(psr.toaerrs)

# Build CARMA(2,1) model
logl_fn, lo, hi, starts, names = model_carma(
    p=2, q=1,
    toas_s=toas_s,
    residuals=residuals,
    toaerrs=toaerrs,
    white_noise='fixed',   # or 'efac' or 'efac+equad'
    n_starts=8,
)

# Fit with Laplace approximation
result = carma_laplace_fit(logl_fn, lo, hi, starts, skip_tk=True)

print('MLE parameters:', dict(zip(names, result['theta_mean'])))
print('logL_max:', result['logl_max'])

# Physical interpretation
tspan_yr = ds.getspan([psr]) / (365.25 * 86400.0)
roots = extract_ar_roots(2, 1, result['theta_mean'], tspan_yr=tspan_yr)
print_roots(roots)
```

## Signal Injection

```python
from carma_pulsar import inject_signal_carma

# Inject CARMA(2,1) with tau=3yr, Q=2.5, MA=[0.5], sigma=5e-8 s
tspan_yr  = 15.59
tau_frac  = 3.0 / tspan_yr

residuals = inject_signal_carma(
    toas_s, p=2, q=1,
    tau_fracs=[tau_frac],
    Q_vals=[2.5],
    ma_coeffs=[0.5],
    sigma=5e-8,
    white_rms=1e-8,
    seed=42,
)
```

## PSD and Comparison

```python
from carma_pulsar import carma_psd, fit_powerlaw_to_psd, bic

freqs_yr = np.arange(1, 31) / tspan_yr
psd = carma_psd(2, 1, result['theta_mean'], freqs_yr, tspan_yr)

log10_A, gamma = fit_powerlaw_to_psd(freqs_yr, psd, tspan_yr)
print(f'Effective PTA params: log10_A={log10_A:.3f}, gamma={gamma:.3f}')

# BIC comparison vs Fourier(30)
bic_carma   = bic(result['logl_max'], len(names), N_toas)
bic_fourier = bic(fourier_logl_max, 2 + 30*2, N_toas)
print(f'ΔBIC (CARMA - Fourier): {bic_carma - bic_fourier:.1f}')
```

## Implementation Notes

### Kernel Backend
- **p=1**: uses `tinygp.kernels.quasisep.Exp` — exact OU process, fully JAX-differentiable
- **p≥2**: uses `tinygp.kernels.quasisep.CARMA.from_quads` with complex-conjugate pairs
- `CARMA.init` (which uses `jnp.roots` / eigenvalues) is **not** used — it does not support JAX gradients

### Gradient Support
- JAX 1st-order gradients work for all supported models → efficient L-BFGS-B optimisation
- JAX 2nd-order gradients are **not** supported (eigenvalue Hessians fail)
- The Laplace engine (`carma_laplace_fit`) uses a **finite-difference Hessian** for posterior covariance

### Numerical Stability
- TOAs are always normalised: `t_norm = (t - t[0]) / T_span` — this is critical (raw MJDs in seconds give O(10⁹) values that destroy the CARMA polynomial coefficients)
- MA coefficients receive a small shift (`_MA_EPS=1e-3`) away from zero to prevent the `h²≥0` constraint violation in tinygp
- For p=3,4 with two complex pairs, some parameter combinations produce NaN obsmodel; the likelihood returns `_BAD=-1e30` in those regions, so the optimizer avoids them

### White Noise Options
| `white_noise=` | Extra params | Description |
|---------------|-------------|-------------|
| `'fixed'`     | none        | Use toaerrs² directly |
| `'efac'`      | EFAC        | Scale toaerrs² by EFAC² |
| `'efac+equad'`| EFAC, log10_EQUAD | Add EQUAD in quadrature |

## File Structure

```
carma_pulsar/
├── __init__.py        — module exports
├── kernels.py         — build_carma_kernel, CARMA_CONFIGS, parameter_names, default_bounds
├── models.py          — model_carma, inject_signal_carma
├── diagnostics.py     — extract_ar_roots, carma_psd, compare_carma_fourier, bic, fit_powerlaw_to_psd
└── laplace.py         — carma_laplace_fit (FD Hessian, multi-start L-BFGS-B)
```

## Validation

Run `carma_validation.ipynb` for five end-to-end tests:

1. **CAR(1) recovery** — OU injection, verify τ error < 30%, ΔlogL < 5
2. **Power-law injection** — B1855+09, log10_A=-14, γ=4.33, CARMA(2,1) vs Fourier
3. **Order sweep** — CARMA(p,p-1) for p∈{1,2,3,4}, BIC comparison
4. **CARMA(2,1) recovery** — injection/recovery test, all params within 3σ
5. **Order selection** — CARMA(3,1) composite signal, BIC selects correct order

## Dependencies

- `tinygp >= 0.3.1`
- `jax` (with x64 enabled)
- `scipy` (for L-BFGS-B)
- `discovery` (`/home/mattm/soft/discovery/src`)
- `laplace_pulsar` (for `theta_from_phi`, `phi_from_theta`, etc.)
