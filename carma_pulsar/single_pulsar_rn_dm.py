"""Single-pulsar RN+DM CARMA(3,2) log-likelihood, bounds, and starting points.

This module provides a 12-parameter joint log-likelihood for a single pulsar
with both achromatic red noise (RN) and dispersion-measure (DM) noise, each
modelled by an independent CARMA32Physical kernel.

The DM kernel is scaled by (1/f²)² = 1/f⁴ to account for the dispersive
delay's frequency dependence: Δt_DM ∝ DM / f², so the DM contribution to
timing residuals at radio frequency f_radio is

    r_DM(t) = K_DM / f_radio²

where K_DM is the DM kernel value (units s·MHz²) and f_radio is in MHz.

Parameter vector
----------------
theta = [
    # RN kernel (achromatic)
    log_tau_real_rn, log_omega_rn, log_Q_rn, beta1_rn, beta2_rn, log_sigma_rn,
    # DM kernel (dispersive)
    log_tau_real_dm, log_omega_dm, log_Q_dm, beta1_dm, beta2_dm, log_sigma_dm,
]

Usage
-----
    from carma_pulsar.single_pulsar_rn_dm import (
        logl_carma32_rn_dm, bounds_lo, bounds_hi, make_starts
    )
    from laplace_pulsar.core import laplace_fit

    lo = bounds_lo(Tspan_yr)
    hi = bounds_hi(Tspan_yr)
    starts = make_starts(Tspan_yr, wvar)
    logl = logl_carma32_rn_dm(toas_yr, residuals_s, wvar_s2, freqs_mhz)
    result = laplace_fit(logl, lo, hi, starts)
"""

import numpy as np
import jax
import jax.numpy as jnp
import tinygp

from .carma32_physical import CARMA32Physical
from .single_pulsar_rn import bounds_lo as _rn_lo, bounds_hi as _rn_hi

YR = 365.25 * 86400.0   # seconds per year

# DM dispersion constant (s·MHz²·pc⁻¹·cm³) — not needed here since
# sigma_dm absorbs the DM amplitude; what matters is the 1/f² scaling.


# ---------------------------------------------------------------------------
# Log-likelihood
# ---------------------------------------------------------------------------

def logl_carma32_rn_dm(toas_yr, residuals_s, wvar_s2, freqs_mhz):
    """Return a callable joint RN+DM log-likelihood.

    The total signal covariance is:

        C = K_RN(t_i, t_j)  +  K_DM(t_i, t_j) / (f_i² f_j²)  +  diag(σ_white²)

    Because CARMA32Physical is a Quasisep (state-space) kernel, the two GP
    components are not directly addable as a single Quasisep kernel (they
    have different pole sets).  Instead we build the dense covariance matrix
    explicitly and evaluate the multivariate Gaussian log-likelihood.

    For N ≤ ~500 TOAs this is fast enough for Laplace optimisation
    (a few ms per call with JAX on CPU).

    Parameters
    ----------
    toas_yr : array-like, shape (N,)
        TOA values in years (sorted ascending).
    residuals_s : array-like, shape (N,)
        Timing residuals in seconds.
    wvar_s2 : array-like or float
        White-noise variance in s².  If scalar, applied uniformly.
    freqs_mhz : array-like, shape (N,)
        Radio frequencies in MHz for each TOA.

    Returns
    -------
    logl_fn : callable(theta) -> scalar JAX float
        Log-likelihood as a function of the 12-element theta vector.
    """
    t  = jnp.array(toas_yr,   dtype=jnp.float64)
    y  = jnp.array(residuals_s, dtype=jnp.float64)
    wn = jnp.array(np.broadcast_to(wvar_s2, np.shape(toas_yr)), dtype=jnp.float64)
    fi = jnp.array(freqs_mhz, dtype=jnp.float64)   # (N,) radio freq in MHz

    # DM scale factors: residual_DM(i) = dm_process(t_i) / f_i²
    # Covariance contribution: K_DM(i,j) / (f_i² f_j²)
    dm_scale = 1.0 / fi**2   # (N,) in MHz⁻²

    def logl_fn(theta):
        # Unpack
        ltr_rn, low_rn, lQ_rn, b1_rn, b2_rn, lsig_rn = (
            theta[0], theta[1], theta[2], theta[3], theta[4], theta[5]
        )
        ltr_dm, low_dm, lQ_dm, b1_dm, b2_dm, lsig_dm = (
            theta[6], theta[7], theta[8], theta[9], theta[10], theta[11]
        )

        # Build RN covariance via tinygp GaussianProcess (quasisep, fast)
        kernel_rn = CARMA32Physical(
            log_tau_real=ltr_rn, log_omega=low_rn, log_Q=lQ_rn,
            beta1=b1_rn, beta2=b2_rn, log_sigma=lsig_rn,
        )
        # Build dense K_RN via vectorised evaluate
        K_rn_fn = jax.vmap(jax.vmap(kernel_rn.evaluate, (None, 0)), (0, None))
        K_rn = K_rn_fn(t, t)   # (N, N)

        # Build DM covariance
        kernel_dm = CARMA32Physical(
            log_tau_real=ltr_dm, log_omega=low_dm, log_Q=lQ_dm,
            beta1=b1_dm, beta2=b2_dm, log_sigma=lsig_dm,
        )
        K_dm_fn = jax.vmap(jax.vmap(kernel_dm.evaluate, (None, 0)), (0, None))
        K_dm_raw = K_dm_fn(t, t)   # (N, N)
        # Apply dispersive scaling: C_DM[i,j] = K_dm[i,j] / (f_i² f_j²)
        K_dm = K_dm_raw * jnp.outer(dm_scale, dm_scale)

        # Total covariance
        C = K_rn + K_dm + jnp.diag(wn)

        # Multivariate Gaussian log-likelihood
        n = t.shape[0]
        L = jnp.linalg.cholesky(C)
        alpha = jnp.linalg.solve(L, y)
        logdet = 2.0 * jnp.sum(jnp.log(jnp.diag(L)))
        log_like = -0.5 * (jnp.dot(alpha, alpha) + logdet + n * jnp.log(2 * jnp.pi))

        # Weak Gaussian prior on MA coefficients (N(0, sigma_beta=1))
        log_prior_beta = -0.5 * (b1_rn**2 + b2_rn**2 + b1_dm**2 + b2_dm**2)
        result = log_like + log_prior_beta
        return jnp.where(jnp.isfinite(result), result, -1e30)

    return logl_fn


# ---------------------------------------------------------------------------
# Bounds (12-param: RN then DM, same physical ranges)
# ---------------------------------------------------------------------------

def bounds_lo(Tspan_yr):
    """Lower bounds for the 12-parameter theta vector.

    Parameters
    ----------
    Tspan_yr : float

    Returns
    -------
    lo : np.ndarray, shape (12,)
    """
    rn_lo = _rn_lo(Tspan_yr)
    return np.concatenate([rn_lo, rn_lo])


def bounds_hi(Tspan_yr):
    """Upper bounds for the 12-parameter theta vector.

    Parameters
    ----------
    Tspan_yr : float

    Returns
    -------
    hi : np.ndarray, shape (12,)
    """
    rn_hi = _rn_hi(Tspan_yr)
    return np.concatenate([rn_hi, rn_hi])


# ---------------------------------------------------------------------------
# Starting points
# ---------------------------------------------------------------------------

def make_starts(Tspan_yr, wvar_s2, residuals_s=None):
    """Generate starting points for the joint 12-parameter optimisation.

    Constructs a 3×3 grid for the RN component (τ_real, Q) and pairs each
    RN start with a single DM start (longer correlation time, lower σ),
    yielding 10 diverse starts total (9 grid + 1 steep-red).

    Parameters
    ----------
    Tspan_yr : float
    wvar_s2 : array-like or float
    residuals_s : array-like or None

    Returns
    -------
    starts : list of np.ndarray, each shape (12,)
    """
    from .single_pulsar_rn import make_starts as rn_starts

    rn = rn_starts(Tspan_yr, wvar_s2, residuals_s=residuals_s)

    # DM start: similar sigma to RN
    sigma_noise = float(np.sqrt(np.mean(wvar_s2)))
    if residuals_s is not None:
        rms_total = float(np.std(residuals_s))
        sigma_dm = float(np.clip(np.sqrt(max(rms_total**2 - sigma_noise**2,
                                             (0.1*rms_total)**2)), 1e-9, 100e-6))
    else:
        sigma_dm = sigma_noise
    log_sigma_dm_start = np.log(float(np.clip(sigma_dm, 1e-9, 100e-6)))

    tau_dm_options = [1.0, 5.0, 10.0, 20.0, Tspan_yr * 0.5]

    starts = []
    for i, rn_theta in enumerate(rn):
        tau_dm = float(np.clip(tau_dm_options[i % len(tau_dm_options)],
                               1.0 / 12.0, 3.0 * Tspan_yr))
        omega_dm = 1.0 / tau_dm
        dm_theta = np.array([
            np.log(tau_dm),
            np.log(omega_dm),
            np.log(2.0),      # Q=2 (mild resonance)
            0.0,              # beta1
            0.0,              # beta2
            log_sigma_dm_start,
        ])
        starts.append(np.concatenate([rn_theta, dm_theta]))

    return starts
