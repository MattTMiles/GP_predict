"""CARMA(p, q) log-likelihood models compatible with carma_laplace_fit().

Parameter layouts (see kernels.py for details):
  p=1: [log10_tau, log10_sigma]
  p=2, q=0: [log10_tau, log_Q, log10_sigma]
  p=2, q=1: [log10_tau, log_Q, ma_1, log10_sigma]
  p=3, q=1/2 (CARMA(2,1)+Exp): [log10_tau_osc, log_Q_osc, ma_1, log10_sigma_osc,
                                  log10_tau_ou, log10_sigma_ou]
  p=4, q=2/3 (CARMA(2,1)+CARMA(2,1)): [log10_tau_1, log_Q_1, ma_1, log10_sigma_1,
                                         log10_tau_2, log_Q_2, ma_2, log10_sigma_2]

All times normalised to T_span. GP operates in dimensionless time t/T_span.
Residuals and sigma are in seconds (raw physical units).
"""

import numpy as np
import jax
import jax.numpy as jnp
import tinygp

from .kernels import build_carma_kernel, parameter_names, default_bounds, CARMA_CONFIGS

YR = 365.25 * 86400.0
_BAD = -1e30


def _make_carma_logl(p, q, toas_s, residuals, wvar,
                     fix_efac=True, fix_equad=True):
    """Return a logl(theta) closure for CARMA(p, q)."""
    t_span = float(toas_s[-1] - toas_s[0])
    toas_norm = (toas_s - toas_s[0]) / t_span

    toas_j  = jnp.array(toas_norm, dtype=jnp.float64)
    resid_j = jnp.array(residuals, dtype=jnp.float64)
    wvar_j  = jnp.array(wvar, dtype=jnp.float64)

    cfg = CARMA_CONFIGS[(p, q)]
    n_carma = cfg['n_params']

    def logl(theta):
        kernel = build_carma_kernel(p, q, theta[:n_carma])

        # White noise diagonal
        if fix_efac and fix_equad:
            diag = wvar_j
        elif not fix_efac and fix_equad:
            efac  = theta[n_carma]
            diag  = efac ** 2 * wvar_j
        elif fix_efac and not fix_equad:
            log10_eq = theta[n_carma]
            diag = wvar_j + 10.0 ** (2 * log10_eq)
        else:
            efac     = theta[n_carma]
            log10_eq = theta[n_carma + 1]
            diag = efac ** 2 * (wvar_j + 10.0 ** (2 * log10_eq))

        gp = tinygp.GaussianProcess(kernel, toas_j, diag=diag)
        lp = gp.log_probability(resid_j)

        return jnp.where(jnp.isfinite(lp), lp, jnp.array(_BAD, dtype=jnp.float64))

    return logl, n_carma


def model_carma(p, q, toas_s, residuals, toaerrs,
                white_noise='fixed', n_starts=8, rng_seed=1234):
    """Build CARMA(p, q) model for carma_laplace_fit().

    Parameters
    ----------
    p, q : int   CARMA orders (p in {1,2,3,4}, q < p)
    toas_s : array   TOAs in seconds
    residuals : array   timing residuals in seconds
    toaerrs : array   TOA uncertainties in seconds
    white_noise : str   'fixed', 'efac', or 'efac+equad'
    n_starts : int   number of starting points
    rng_seed : int

    Returns
    -------
    logl_fn, lo, hi, starts, names
      logl_fn is JIT-compiled on CPU device.
    """
    wvar = toaerrs ** 2
    fix_efac  = (white_noise == 'fixed')
    fix_equad = (white_noise != 'efac+equad')

    logl_base, n_carma = _make_carma_logl(
        p, q, toas_s, residuals, wvar,
        fix_efac=fix_efac, fix_equad=fix_equad
    )

    cpu = jax.devices('cpu')[0]
    logl_cpu = jax.jit(logl_base, device=cpu)

    lo_carma, hi_carma = default_bounds(p, q)
    lo = list(lo_carma)
    hi = list(hi_carma)
    names = list(parameter_names(p, q))

    if white_noise == 'efac':
        lo += [0.1];    hi += [10.0];   names += ['efac']
    elif white_noise == 'efac+equad':
        lo += [0.1, -8.5];  hi += [10.0, -5.0]
        names += ['efac', 'log10_equad']

    starts = _generate_starts(p, q, CARMA_CONFIGS[(p, q)], n_starts, lo, hi)
    return logl_cpu, lo, hi, starts, names


def _generate_starts(p, q, cfg, n_starts, lo, hi):
    """Generate physically motivated starting points."""
    kind = cfg['kind']

    tau_grid = [-1.5, -1.0, -0.5, 0.0, 0.3, -0.8, -1.2, 0.2]
    Q_grid   = [1.0, 1.5, 2.0, 2.5, 3.0]
    sig_grid = [-7.0, -8.0, -6.0, -9.0, -10.0, -5.0, -7.5, -8.5]

    starts = []
    for i in range(n_starts):
        tau_v  = tau_grid[i % len(tau_grid)]
        Q_v    = Q_grid[i % len(Q_grid)]
        sig_v  = sig_grid[i % len(sig_grid)]
        tau_v2 = tau_grid[(i + 3) % len(tau_grid)]
        Q_v2   = Q_grid[(i + 2) % len(Q_grid)]
        sig_v2 = sig_grid[(i + 4) % len(sig_grid)]

        if kind == 'exp':
            s = [tau_v, sig_v]
        elif kind == 'carma2':
            n_ma = cfg['n_ma']
            s = [tau_v, Q_v] + [0.1] * n_ma + [sig_v]
        elif kind == 'carma2+exp':
            s = [tau_v, Q_v, 0.1, sig_v, tau_v2, sig_v2]
        elif kind == 'carma2x2':
            s = [tau_v, Q_v, 0.1, sig_v, tau_v2, Q_v2, 0.1, sig_v2]
        else:
            s = lo[:]  # fallback

        # Clip to bounds
        s = [max(lo[k], min(hi[k], s[k])) for k in range(len(s))]
        starts.append(s)

    return starts


# ---------------------------------------------------------------------------
# Signal injection via tinygp sample
# ---------------------------------------------------------------------------

def inject_signal_carma(toas_s, p, q, tau_fracs, Q_vals,
                        ma_coeffs=None, sigma=1e-7,
                        white_rms=1e-8, seed=42):
    """Simulate a CARMA(p, q) realization at given TOAs.

    Parameters
    ----------
    toas_s : array   TOAs in seconds
    p, q : int   CARMA orders
    tau_fracs : list of float   tau_i / T_span for each oscillator pair (length 1 for p=1,2)
                For p=3: [tau_osc_frac, tau_ou_frac]
                For p=4: [tau_1_frac, tau_2_frac]
    Q_vals : list of float   quality factors per oscillator pair (empty for p=1)
    ma_coeffs : list or None   MA coefficients per oscillator (1 per oscillator for p>=3)
                For p=2: single list [ma_1]; for p=3/4: [ma_osc] or [ma_1, ma_2]
    sigma : float or list   GP amplitude(s) in seconds; scalar applies to all components
    white_rms : float   white noise rms (seconds)
    seed : int

    Returns
    -------
    residuals : array  simulated residuals in seconds
    """
    rng = np.random.RandomState(seed)
    cfg = CARMA_CONFIGS[(p, q)]
    kind = cfg['kind']

    t_span = float(toas_s[-1] - toas_s[0])
    toas_norm = (toas_s - toas_s[0]) / t_span
    toas_j = jnp.array(toas_norm, dtype=jnp.float64)

    # Normalise sigma to list
    if np.isscalar(sigma):
        sigma_list = [sigma] * (1 if kind in ('exp', 'carma2') else 2)
    else:
        sigma_list = list(sigma)

    if kind == 'exp':
        theta = jnp.array([np.log10(tau_fracs[0]), np.log10(sigma_list[0])],
                           dtype=jnp.float64)
    elif kind == 'carma2':
        n_ma = cfg['n_ma']
        ma = list(ma_coeffs) if ma_coeffs is not None else [0.1] * n_ma
        theta = jnp.array(
            [np.log10(tau_fracs[0]), np.log(Q_vals[0])] + ma[:n_ma] + [np.log10(sigma_list[0])],
            dtype=jnp.float64
        )
    elif kind == 'carma2+exp':
        ma1 = (ma_coeffs[0] if ma_coeffs is not None else 0.1)
        theta = jnp.array([
            np.log10(tau_fracs[0]), np.log(Q_vals[0]), ma1, np.log10(sigma_list[0]),
            np.log10(tau_fracs[1]), np.log10(sigma_list[1] if len(sigma_list) > 1 else sigma_list[0]),
        ], dtype=jnp.float64)
    elif kind == 'carma2x2':
        ma1 = (ma_coeffs[0] if ma_coeffs is not None else 0.1)
        ma2 = (ma_coeffs[1] if ma_coeffs is not None and len(ma_coeffs) > 1 else 0.1)
        theta = jnp.array([
            np.log10(tau_fracs[0]), np.log(Q_vals[0]), ma1, np.log10(sigma_list[0]),
            np.log10(tau_fracs[1]), np.log(Q_vals[1]), ma2,
            np.log10(sigma_list[1] if len(sigma_list) > 1 else sigma_list[0]),
        ], dtype=jnp.float64)
    else:
        raise ValueError(f'Unknown kind {kind!r}')

    kernel = build_carma_kernel(p, q, theta)
    # Use a small but numerically safe nugget (1e-30 causes Cholesky failures for N>~1000)
    gp = tinygp.GaussianProcess(kernel, toas_j, diag=jnp.full(len(toas_s), 1e-20))
    signal = np.array(gp.sample(jax.random.PRNGKey(seed)))

    white = rng.randn(len(toas_s)) * white_rms
    return signal + white
