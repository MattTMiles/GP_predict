"""Core Laplace engine: transforms, optimization, TK correction."""

import numpy as np
import time

import jax
import jax.numpy as jnp
from scipy.optimize import minimize


# ---------------------------------------------------------------------------
# Logit reparametrization: bounded θ ↔ unconstrained φ
# ---------------------------------------------------------------------------

def theta_from_phi(phi, lo, hi):
    """Sigmoid transform: φ (unconstrained) → θ (bounded [lo, hi])."""
    return lo + (hi - lo) * jax.nn.sigmoid(phi)


def phi_from_theta(theta, lo, hi):
    """Logit transform: θ (bounded [lo, hi]) → φ (unconstrained)."""
    p = (theta - lo) / (hi - lo)
    p = jnp.clip(p, 1e-7, 1 - 1e-7)
    return jnp.log(p / (1 - p))


def log_jacobian(phi, lo, hi):
    """Log |dθ/dφ| for the sigmoid transform."""
    return jnp.sum(
        jnp.log(hi - lo) + jax.nn.log_sigmoid(phi) + jax.nn.log_sigmoid(-phi)
    )


# ---------------------------------------------------------------------------
# Multi-start optimization
# ---------------------------------------------------------------------------

def _multistart_minimize(obj, starts_phi, **opt_kwargs):
    """L-BFGS-B from multiple starting points, return best result."""
    best = None
    for phi0 in starts_phi:
        try:
            res = minimize(
                obj, x0=np.array(phi0, dtype=np.float64),
                method='L-BFGS-B', jac=True,
                bounds=[(-20, 20)] * len(phi0), **opt_kwargs,
            )
            if best is None or res.fun < best.fun:
                best = res
        except Exception:
            continue
    return best


# ---------------------------------------------------------------------------
# Tierney-Kadane third-order correction
# ---------------------------------------------------------------------------

def _third_order_correction(hess_func, phi_mle, cov_phi,
                            max_delta_sigma=0.5, eps=1e-5):
    """FD-based TK correction to the posterior mean."""
    n = len(phi_mle)
    phi_j = jnp.array(phi_mle)
    traces = np.zeros(n)
    for j in range(n):
        ej = np.zeros(n)
        ej[j] = eps
        H_plus = np.array(hess_func(phi_j + ej))
        H_minus = np.array(hess_func(phi_j - ej))
        T_j = (H_plus - H_minus) / (2 * eps)
        traces[j] = np.trace(cov_phi @ T_j)
    correction = 0.5 * cov_phi @ traces
    sigma = np.sqrt(np.diag(cov_phi))
    if np.max(np.abs(correction / sigma)) > max_delta_sigma:
        correction = np.zeros(n)
    return correction


# ---------------------------------------------------------------------------
# Transform stats back to θ-space
# ---------------------------------------------------------------------------

def phi_to_theta_stats(phi_mean, cov_phi, lo, hi):
    """Convert Gaussian stats in φ-space to θ-space via delta method."""
    theta_mean = np.array(theta_from_phi(jnp.array(phi_mean), lo, hi))
    s = np.array(jax.nn.sigmoid(jnp.array(phi_mean)))
    J_diag = np.array(hi - lo) * s * (1 - s)
    cov_theta = np.diag(J_diag) @ cov_phi @ np.diag(J_diag)
    return theta_mean, cov_theta


# ---------------------------------------------------------------------------
# Main Laplace fit
# ---------------------------------------------------------------------------

def laplace_fit(logl_fn, bounds_lo, bounds_hi, starts_theta,
                n_keep=4, maxiter=500, ftol=1e-13, gtol=1e-7):
    """Generic Laplace approximation for a marginalized log-likelihood.

    Parameters
    ----------
    logl_fn : callable(theta) -> scalar
        Log-likelihood as a function of physical parameters θ.
    bounds_lo, bounds_hi : array-like
        Lower/upper bounds for each parameter.
    starts_theta : list of array-like
        Starting points in θ-space.
    n_keep : int
        Number of best starts to optimize after pre-screening.
    maxiter, ftol, gtol : float
        L-BFGS-B optimizer settings.

    Returns
    -------
    dict with keys:
        theta_mean, cov_theta : posterior mean and covariance in θ-space
        phi_mean, cov_phi : posterior mean and covariance in φ-space
        correction : TK correction vector (in φ-space)
        logl_max : log-likelihood at MLE
        t_seconds : wall-clock time (excludes JIT compilation)
    """
    lo = jnp.array(bounds_lo, dtype=jnp.float64)
    hi = jnp.array(bounds_hi, dtype=jnp.float64)

    def log_posterior(phi):
        theta = theta_from_phi(phi, lo, hi)
        return logl_fn(theta) + log_jacobian(phi, lo, hi)

    vg = jax.jit(jax.value_and_grad(lambda phi: -log_posterior(phi)))
    hess = jax.jit(jax.hessian(log_posterior))

    # JIT warmup
    phi_test = phi_from_theta(
        jnp.array(starts_theta[0], dtype=jnp.float64), lo, hi
    )
    v_, g_ = vg(phi_test)
    jax.block_until_ready((v_, g_))
    h_ = hess(phi_test)
    jax.block_until_ready(h_)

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
        start_vals = [(obj(s)[0], i) for i, s in enumerate(starts_phi)]
        start_vals.sort()
        starts_phi = [starts_phi[i] for _, i in start_vals[:n_keep]]

    # Optimize + Hessian + TK
    t0 = time.perf_counter()
    res = _multistart_minimize(
        obj, starts_phi,
        options={'maxiter': maxiter, 'ftol': ftol, 'gtol': gtol},
    )
    H = np.array(hess(jnp.array(res.x)))
    cov_phi = np.linalg.inv(-H)
    correction = _third_order_correction(hess, res.x, cov_phi)
    phi_mean = res.x + correction
    theta_mean, cov_theta = phi_to_theta_stats(phi_mean, cov_phi, lo, hi)
    logl_max = -res.fun  # objective was -log_posterior; logl_max ≈ log_posterior at MLE
    t_elapsed = time.perf_counter() - t0

    return {
        'theta_mean': theta_mean,
        'cov_theta': cov_theta,
        'phi_mean': phi_mean,
        'cov_phi': cov_phi,
        'correction': correction,
        'logl_max': logl_max,
        't_seconds': t_elapsed,
        'nfev': res.nfev,
        'nit': res.nit,
    }
