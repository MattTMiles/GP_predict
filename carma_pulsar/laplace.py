"""CARMA-compatible Laplace approximation engine.

Mirrors laplace_pulsar.core.laplace_fit() but uses a finite-difference Hessian
instead of jax.hessian(). This is necessary because CARMA kernels internally
call jnp.roots (via eigenvalue decomposition), which does not support 2nd-order
JAX autodiff.

The gradient (1st-order) still uses JAX autodiff, so optimisation is efficient.
Only the Hessian estimation (for posterior covariance) falls back to FD.
"""

import numpy as np
import time

import jax
import jax.numpy as jnp
from scipy.optimize import minimize

from laplace_pulsar.core import (
    theta_from_phi,
    phi_from_theta,
    log_jacobian,
    phi_to_theta_stats,
)


# ---------------------------------------------------------------------------
# Finite-difference Hessian
# ---------------------------------------------------------------------------

def _fd_hessian(f, x, eps=1e-4):
    """Central-difference Hessian of scalar function f at x."""
    n = len(x)
    H = np.zeros((n, n))
    f0 = float(f(jnp.array(x)))
    for i in range(n):
        for j in range(i, n):
            ei = np.zeros(n); ei[i] = eps
            ej = np.zeros(n); ej[j] = eps
            fpp = float(f(jnp.array(x + ei + ej)))
            fpm = float(f(jnp.array(x + ei - ej)))
            fmp = float(f(jnp.array(x - ei + ej)))
            fmm = float(f(jnp.array(x - ei - ej)))
            H[i, j] = H[j, i] = (fpp - fpm - fmp + fmm) / (4 * eps * eps)
    return H


def _fd_third_order(f_fn, phi_mle, cov_phi, eps=1e-4, max_delta_sigma=0.5):
    """FD-based Tierney-Kadane third-order correction (same as laplace_pulsar)."""
    n = len(phi_mle)
    traces = np.zeros(n)
    for j in range(n):
        ej = np.zeros(n); ej[j] = eps
        H_plus  = _fd_hessian(f_fn, phi_mle + ej, eps=eps)
        H_minus = _fd_hessian(f_fn, phi_mle - ej, eps=eps)
        T_j = (H_plus - H_minus) / (2 * eps)
        traces[j] = np.trace(cov_phi @ T_j)
    correction = 0.5 * cov_phi @ traces
    sigma = np.sqrt(np.diag(cov_phi))
    if np.max(np.abs(correction / (sigma + 1e-30))) > max_delta_sigma:
        correction = np.zeros(n)
    return correction


# ---------------------------------------------------------------------------
# Multi-start optimiser (gradient via JAX, Hessian via FD)
# ---------------------------------------------------------------------------

def carma_laplace_fit(logl_fn, bounds_lo, bounds_hi, starts_theta,
                      n_keep=4, maxiter=500, ftol=1e-13, gtol=1e-7,
                      hess_eps=1e-4, skip_tk=False):
    """Laplace approximation for CARMA log-likelihood.

    Identical API to laplace_pulsar.core.laplace_fit() but uses a
    finite-difference Hessian to work around JAX's lack of 2nd-order
    gradients through jnp.roots.

    Parameters
    ----------
    logl_fn : callable(theta) -> scalar
    bounds_lo, bounds_hi : array-like
    starts_theta : list of array-like
    n_keep : int
    maxiter, ftol, gtol : optimizer settings
    hess_eps : float  step size for FD Hessian (default 1e-4)
    skip_tk : bool  skip TK third-order correction (much faster, saves ~n^3 logl evals)

    Returns
    -------
    dict  same keys as laplace_pulsar.core.laplace_fit()
    """
    lo = jnp.array(bounds_lo, dtype=jnp.float64)
    hi = jnp.array(bounds_hi, dtype=jnp.float64)

    def log_posterior(phi):
        theta = theta_from_phi(phi, lo, hi)
        return logl_fn(theta) + log_jacobian(phi, lo, hi)

    # Gradient via JAX (works: only 1st-order through jnp.roots eigenvalues)
    vg = jax.jit(jax.value_and_grad(lambda phi: -log_posterior(phi)))

    # JIT warmup
    phi_test = phi_from_theta(
        jnp.array(starts_theta[0], dtype=jnp.float64), lo, hi
    )
    v_, g_ = vg(phi_test)
    jax.block_until_ready((v_, g_))

    def obj(x):
        v, g = vg(jnp.array(x, dtype=jnp.float64))
        return float(v), np.array(g, dtype=np.float64)

    # Convert starts to φ-space
    starts_phi = [
        np.array(phi_from_theta(jnp.array(s, dtype=jnp.float64), lo, hi))
        for s in starts_theta
    ]

    # Pre-screen: keep best n_keep
    if n_keep and n_keep < len(starts_phi):
        start_vals = []
        for i, s in enumerate(starts_phi):
            try:
                start_vals.append((obj(s)[0], i))
            except Exception:
                start_vals.append((1e30, i))
        start_vals.sort()
        starts_phi = [starts_phi[i] for _, i in start_vals[:n_keep]]

    t0 = time.perf_counter()

    # Multi-start optimisation
    best = None
    for phi0 in starts_phi:
        try:
            res = minimize(
                obj, x0=np.array(phi0, dtype=np.float64),
                method='L-BFGS-B', jac=True,
                bounds=[(-20, 20)] * len(phi0),
                options={'maxiter': maxiter, 'ftol': ftol, 'gtol': gtol},
            )
            if best is None or res.fun < best.fun:
                best = res
        except Exception:
            continue

    phi_mle = best.x

    # FD Hessian of log_posterior at MLE
    def lp_scalar(phi_np):
        return float(log_posterior(jnp.array(phi_np, dtype=jnp.float64)))

    H = _fd_hessian(lp_scalar, phi_mle, eps=hess_eps)
    # H is Hessian of log_posterior => covariance = -H^{-1}
    try:
        cov_phi = np.linalg.inv(-H)
        # Ensure PSD
        eigvals = np.linalg.eigvalsh(cov_phi)
        if np.any(eigvals < 0):
            # Regularise
            cov_phi += np.eye(len(phi_mle)) * (-eigvals.min() + 1e-10)
    except np.linalg.LinAlgError:
        cov_phi = np.eye(len(phi_mle)) * 1e-4

    # TK correction
    if skip_tk:
        correction = np.zeros(len(phi_mle))
    else:
        correction = _fd_third_order(lp_scalar, phi_mle, cov_phi)

    phi_mean = phi_mle + correction
    theta_mean, cov_theta = phi_to_theta_stats(phi_mean, cov_phi, lo, hi)
    logl_max = -best.fun
    t_elapsed = time.perf_counter() - t0

    return {
        'theta_mean': theta_mean,
        'cov_theta': cov_theta,
        'phi_mean': phi_mean,
        'cov_phi': cov_phi,
        'correction': correction,
        'logl_max': logl_max,
        't_seconds': t_elapsed,
        'nfev': best.nfev,
        'nit': best.nit,
    }
