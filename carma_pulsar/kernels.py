"""CARMA(p, q) kernel construction using tinygp.

Physical parameterisation:
  - tau is parameterised as log10(tau / T_span) (dimensionless fraction)
    bounded to [-2, +0.7] => tau in [0.01*T, 5*T]
  - Q is log_Q, bounded [0.7, 4.0] => Q in [2, 55]  (complex roots only)
  - For p=1: uses tinygp Exp (OU) kernel
  - For p=2: uses CARMA.from_quads with one complex pair — always valid
  - For p=3: CARMA(2, min(q,1)) + Exp  (oscillator + OU)
             params: [log10_tau_osc, log_Q, (ma_1 if q>=1), log10_sigma_osc,
                      log10_tau_ou, log10_sigma_ou]
  - For p=4: CARMA(2,1) + CARMA(2,1)  (two oscillators, each with MA)
             params: [log10_tau_1, log_Q_1, ma_1, log10_sigma_1,
                      log10_tau_2, log_Q_2, ma_2, log10_sigma_2]

Key insight: Two-pair CARMA.from_quads has 0% valid parameter space
(h²≥0 constraint always violated). Sum of two quasisep kernels is the
correct and always-valid approach for p>=3.

Notes on gradients:
  - CARMA.from_quads uses poly multiplication only — JAX gradient works
  - Exp kernel — JAX gradient works
  - Sum of quasisep kernels — JAX gradient works
"""

import jax.numpy as jnp
import numpy as np
from tinygp.kernels.quasisep import CARMA, Exp

# ---------------------------------------------------------------------------
# Supported (p, q) configurations
# ---------------------------------------------------------------------------
# Each entry describes parameter layout:
#   'kind': 'exp'        => p=1, Exp kernel
#           'carma2'     => p=2, single CARMA(2,q)
#           'carma2+exp' => p=3, CARMA(2, min(q,1)) + Exp
#           'carma2x2'   => p=4, CARMA(2,1) + CARMA(2,1)
CARMA_CONFIGS = {
    (1, 0): {'kind': 'exp',        'n_params': 2},
    (2, 0): {'kind': 'carma2',     'n_params': 3, 'n_ma': 0},
    (2, 1): {'kind': 'carma2',     'n_params': 4, 'n_ma': 1},
    (3, 1): {'kind': 'carma2+exp', 'n_params': 6, 'n_ma_osc': 1},
    (3, 2): {'kind': 'carma2+exp', 'n_params': 6, 'n_ma_osc': 1},  # q=2 capped at 1 MA for osc part
    (4, 2): {'kind': 'carma2x2',   'n_params': 8},
    (4, 3): {'kind': 'carma2x2',   'n_params': 8},
}

_BAD_LOGL = -1e30
_MA_EPS = 1e-3


def build_carma_kernel(p, q, theta):
    """Build a CARMA(p, q) kernel from physical parameters.

    Parameter layouts
    -----------------
    p=1:
        [log10_tau_frac, log10_sigma]

    p=2, q=0:
        [log10_tau_frac, log_Q, log10_sigma]

    p=2, q=1:
        [log10_tau_frac, log_Q, ma_1, log10_sigma]

    p=3, q=1 or q=2  (CARMA(2,1) + Exp):
        [log10_tau_osc, log_Q_osc, ma_1, log10_sigma_osc,
         log10_tau_ou,  log10_sigma_ou]

    p=4, q=2 or q=3  (CARMA(2,1) + CARMA(2,1)):
        [log10_tau_1, log_Q_1, ma_1, log10_sigma_1,
         log10_tau_2, log_Q_2, ma_2, log10_sigma_2]
    """
    cfg = CARMA_CONFIGS[(p, q)]
    theta = jnp.asarray(theta, dtype=jnp.float64)
    kind = cfg['kind']

    if kind == 'exp':
        tau_frac = 10.0 ** theta[0]
        sigma    = 10.0 ** theta[1]
        return sigma ** 2 * Exp(scale=tau_frac)

    if kind == 'carma2':
        return _build_carma2(theta[0], theta[1],
                             theta[2:2 + cfg['n_ma']],
                             theta[2 + cfg['n_ma']])

    if kind == 'carma2+exp':
        # theta[0..3]: oscillator CARMA(2,1)
        # theta[4..5]: OU Exp
        k_osc = _build_carma2(theta[0], theta[1], theta[2:3], theta[3])
        tau_ou  = 10.0 ** theta[4]
        sig_ou  = 10.0 ** theta[5]
        k_ou    = sig_ou ** 2 * Exp(scale=tau_ou)
        return k_osc + k_ou

    if kind == 'carma2x2':
        # theta[0..3]: first CARMA(2,1); theta[4..7]: second CARMA(2,1)
        k1 = _build_carma2(theta[0], theta[1], theta[2:3], theta[3])
        k2 = _build_carma2(theta[4], theta[5], theta[6:7], theta[7])
        return k1 + k2

    raise ValueError(f'Unknown kind {kind!r}')


def _build_carma2(log10_tau, log_Q, ma_arr, log10_sigma):
    """Build a single CARMA(2, n_ma) kernel. Always valid for complex roots."""
    tau_frac = 10.0 ** log10_tau
    Q        = jnp.exp(log_Q)
    sigma    = 10.0 ** log10_sigma

    c1 = 1.0 / tau_frac
    c0 = (Q / tau_frac) ** 2
    alpha_quads = jnp.array([c0, c1], dtype=jnp.float64)

    ma_arr = jnp.asarray(ma_arr, dtype=jnp.float64)
    if ma_arr.shape[0] == 0:
        beta_quads = jnp.array([], dtype=jnp.float64)
    else:
        beta_quads = ma_arr + _MA_EPS * jnp.where(ma_arr >= 0, 1.0, -1.0)

    return CARMA.from_quads(alpha_quads, beta_quads, jnp.array([sigma], dtype=jnp.float64))


def parameter_names(p, q):
    """Return list of parameter names for CARMA(p, q)."""
    cfg = CARMA_CONFIGS[(p, q)]
    kind = cfg['kind']

    if kind == 'exp':
        return ['log10_tau', 'log10_sigma']

    if kind == 'carma2':
        names = ['log10_tau', 'log_Q']
        for j in range(cfg['n_ma']):
            names.append(f'ma_{j+1}')
        names.append('log10_sigma')
        return names

    if kind == 'carma2+exp':
        return ['log10_tau_osc', 'log_Q_osc', 'ma_1', 'log10_sigma_osc',
                'log10_tau_ou', 'log10_sigma_ou']

    if kind == 'carma2x2':
        return ['log10_tau_1', 'log_Q_1', 'ma_1', 'log10_sigma_1',
                'log10_tau_2', 'log_Q_2', 'ma_2', 'log10_sigma_2']

    raise ValueError(f'Unknown kind {kind!r}')


def default_bounds(p, q):
    """Return (lo, hi) bounds for each parameter.

    tau:        log10(tau/Tspan) in [-2, +0.7]
    log_Q:      [0.7, 4.0]   => Q in [2, 55]   (ensures complex roots; Q>0.5)
    MA:         [-5, 5]
    log10_sigma:[-25, -4]   => sigma up to 0.1 ms (covers nHz pulsar noise)
    """
    cfg = CARMA_CONFIGS[(p, q)]
    kind = cfg['kind']

    if kind == 'exp':
        return [-2.0, -25.0], [0.7, -4.0]

    if kind == 'carma2':
        lo = [-2.0, 0.7] + [-5.0] * cfg['n_ma'] + [-25.0]
        hi = [ 0.7, 4.0] + [ 5.0] * cfg['n_ma'] + [ -4.0]
        return lo, hi

    if kind == 'carma2+exp':
        # osc: tau, Q, ma, sigma_osc; ou: tau_ou, sigma_ou
        lo = [-2.0, 0.7, -5.0, -25.0,   -2.0, -25.0]
        hi = [ 0.7, 4.0,  5.0,  -4.0,    0.7,  -4.0]
        return lo, hi

    if kind == 'carma2x2':
        lo = [-2.0, 0.7, -5.0, -25.0,   -2.0, 0.7, -5.0, -25.0]
        hi = [ 0.7, 4.0,  5.0,  -4.0,    0.7, 4.0,  5.0,  -4.0]
        return lo, hi

    raise ValueError(f'Unknown kind {kind!r}')
