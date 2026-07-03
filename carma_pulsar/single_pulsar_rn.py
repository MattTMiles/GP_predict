"""Single-pulsar RN-only CARMA(3,2) log-likelihood, bounds, and starting points.

This module provides the 6-parameter CARMA32Physical log-likelihood for a
single pulsar with red noise only (no DM).  All times are in years; all
residuals and noise amplitudes are in seconds.

Parameter vector
----------------
theta = [log_tau_real, log_omega, log_Q, beta1, beta2, log_sigma]

  log_tau_real : log of OU relaxation time in years
  log_omega    : log of oscillator angular frequency in rad/yr
  log_Q        : log of oscillator quality factor
  beta1        : MA coefficient β₁ (yr units)
  beta2        : MA coefficient β₂ (yr² units)
  log_sigma    : log of GP amplitude in seconds

Usage
-----
    from carma_pulsar.single_pulsar_rn import (
        logl_carma32_rn, bounds_lo, bounds_hi, make_starts
    )
    from laplace_pulsar.core import laplace_fit

    lo, hi = bounds_lo(Tspan_yr), bounds_hi(Tspan_yr)
    starts = make_starts(Tspan_yr, wvar)
    logl = logl_carma32_rn(toas_yr, residuals_s, wvar)
    result = laplace_fit(logl, lo, hi, starts)
"""

import numpy as np
import jax
import jax.numpy as jnp
import tinygp

from .carma32_physical import CARMA32Physical

YR = 365.25 * 86400.0   # seconds per year


# ---------------------------------------------------------------------------
# Log-likelihood
# ---------------------------------------------------------------------------

def logl_carma32_rn(toas_yr, residuals_s, wvar_s2):
    """Return a callable log-likelihood for CARMA32Physical RN-only model.

    The GP kernel is CARMA32Physical evaluated in year units; white noise
    is treated as a fixed diagonal with variance ``wvar_s2`` (per-TOA or
    scalar).

    Parameters
    ----------
    toas_yr : array-like, shape (N,)
        TOA values in years (sorted ascending).
    residuals_s : array-like, shape (N,)
        Timing residuals in seconds.
    wvar_s2 : array-like or float
        White-noise variance in s².  If scalar, applied uniformly.

    Returns
    -------
    logl_fn : callable(theta) -> scalar JAX float
        Log-likelihood as a function of the 6-element theta vector.
    """
    t = jnp.array(toas_yr, dtype=jnp.float64)
    y = jnp.array(residuals_s, dtype=jnp.float64)
    noise = jnp.array(np.broadcast_to(wvar_s2, t.shape), dtype=jnp.float64)

    def logl_fn(theta):
        log_tau_real, log_omega, log_Q, beta1, beta2, log_sigma = (
            theta[0], theta[1], theta[2], theta[3], theta[4], theta[5]
        )
        kernel = CARMA32Physical(
            log_tau_real=log_tau_real,
            log_omega=log_omega,
            log_Q=log_Q,
            beta1=beta1,
            beta2=beta2,
            log_sigma=log_sigma,
        )
        gp = tinygp.GaussianProcess(kernel, t, diag=noise)
        # Weak Gaussian prior on MA coefficients to regularise flat directions
        # N(0, sigma_beta=1): log p(beta) = -beta^2 / 2
        log_prior_beta = -0.5 * (beta1**2 + beta2**2)
        lp = gp.log_probability(y)
        return lp + log_prior_beta

    return logl_fn


# ---------------------------------------------------------------------------
# Bounds
# ---------------------------------------------------------------------------

def bounds_lo(Tspan_yr):
    """Lower bounds for theta in physical space.

    Parameters
    ----------
    Tspan_yr : float
        Data time span in years.

    Returns
    -------
    lo : np.ndarray, shape (6,)
    """
    month_yr = 1.0 / 12.0
    return np.array([
        np.log(month_yr),                    # log_tau_real: min 1 month
        np.log(2 * np.pi / Tspan_yr),        # log_omega: min 1 cycle over Tspan
        np.log(0.1),                         # log_Q: min Q=0.1
        -5.0,                                # beta1 (reduced range)
        -5.0,                                # beta2 (reduced range)
        np.log(1e-9),                        # log_sigma: min 1 ns
    ])


def bounds_hi(Tspan_yr):
    """Upper bounds for theta in physical space.

    Parameters
    ----------
    Tspan_yr : float
        Data time span in years.

    Returns
    -------
    hi : np.ndarray, shape (6,)
    """
    return np.array([
        np.log(3.0 * Tspan_yr),             # log_tau_real: max 3×Tspan
        np.log(2 * np.pi * 30.0 / Tspan_yr),# log_omega: max 30 cycles over Tspan
        np.log(100.0),                       # log_Q: max Q=100
        5.0,                                 # beta1 (reduced range)
        5.0,                                 # beta2 (reduced range)
        np.log(100e-6),                      # log_sigma: max 100 μs
    ])


# ---------------------------------------------------------------------------
# Starting points
# ---------------------------------------------------------------------------

def make_starts(Tspan_yr, wvar_s2, residuals_s=None):
    """Generate a grid of starting points for multi-start optimisation.

    Constructs a (τ_real, Q) grid:
        τ_real ∈ {0.5, 5, 20} yr,   Q ∈ {0.5, 2, 10}

    with ω = 1/τ_real, β₁ = β₂ = 0, σ initialised based on the residual
    rms or a fallback heuristic.  A total of 5 diverse starts are returned.

    Parameters
    ----------
    Tspan_yr : float
        Data time span in years.
    wvar_s2 : array-like or float
        White-noise variance in s² (used to set a sensible σ start).
    residuals_s : array-like or None
        Observed timing residuals in seconds.  If provided, σ is initialised
        at half the residual rms (a proxy for the GP amplitude).  Otherwise
        a fallback based on the noise floor is used.

    Returns
    -------
    starts : list of np.ndarray, each shape (6,)
    """
    sigma_noise = float(np.sqrt(np.mean(wvar_s2)))
    if residuals_s is not None:
        # GP amplitude ≈ sqrt(rms² - white_noise²), clamped to [1ns, 100μs]
        rms_total = float(np.std(residuals_s))
        sigma_gp = np.sqrt(max(rms_total**2 - sigma_noise**2, (0.1 * rms_total)**2))
    else:
        # Fallback: assume GP ~= noise floor
        sigma_gp = sigma_noise
    sigma_gp = float(np.clip(sigma_gp, 1e-9, 100e-6))
    log_sigma_start = np.log(sigma_gp)

    tau_grid = [0.5, 5.0, 20.0]   # years
    Q_grid   = [0.501, 2.0, 10.0]  # 0.501 instead of 0.5: Q=0.5 is the critical-damping
    # point where d(beta)/d(log_Q) is infinite (sqrt branch point), making the JAX
    # gradient undefined at exactly Q=0.5.  The kernel VALUE is continuous and finite at
    # Q=0.5 (the transition_matrix fix ensures this), so the sampler can explore Q≈0.5
    # freely; we just avoid seeding the chain exactly on the branch point.

    # Clip τ to be within bounds
    tau_min = np.exp(np.log(1.0 / 12.0))
    tau_max = 3.0 * Tspan_yr

    starts = []
    for tau in tau_grid:
        tau_clipped = float(np.clip(tau, tau_min, tau_max))
        omega = 1.0 / tau_clipped               # rad/yr (set to 1/τ)
        for Q in Q_grid:
            theta0 = np.array([
                np.log(tau_clipped),
                np.log(omega),
                np.log(Q),
                0.0,                             # beta1
                0.0,                             # beta2
                log_sigma_start,
            ])
            starts.append(theta0)

    # Also add a "steep red" start: long tau, high Q → steep PSD at low frequencies
    tau_red = float(np.clip(Tspan_yr * 0.5, tau_min, tau_max))
    starts.append(np.array([
        np.log(tau_red),
        np.log(1.0 / tau_red),
        np.log(5.0),     # Q=5
        0.0, 0.0,
        log_sigma_start,
    ]))

    # Return all 10 starts: full 3×3 (τ, Q) grid + steep-red start.
    # Q=0.5 starts are now valid following the fix of the critical-damping
    # singularity (d12=0) in transition_matrix.
    return starts
