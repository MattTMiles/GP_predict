"""Posterior sampling and corner plots."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy.special import expit
import jax
import jax.numpy as jnp


def sample_laplace(phi_mean, cov_phi, lo, hi, n_samples=5000, seed=42):
    """Draw samples from Laplace Gaussian in φ-space, transform to θ-space."""
    rng = np.random.default_rng(seed)
    phi_samples = rng.multivariate_normal(phi_mean, cov_phi, size=n_samples)
    lo_np = np.array(lo, dtype=np.float64)
    hi_np = np.array(hi, dtype=np.float64)
    return lo_np + (hi_np - lo_np) * expit(phi_samples)


def sample_laplace_is(logl, result, lo, hi, n_samples=5000, scale=2.0,
                      seed=42):
    """Importance-sampling correction to the Laplace posterior.

    Samples from an overdispersed Gaussian proposal in logit space,
    evaluates the true log-likelihood at each sample, and computes
    importance weights.  Returns (theta_samples, weights) suitable
    for weighted corner plots or weighted summary statistics.

    Parameters
    ----------
    logl : callable
        JAX log-likelihood function θ → scalar.
    result : dict
        Output of laplace_fit (must contain phi_mean, cov_phi).
    lo, hi : array-like
        Parameter bounds.
    n_samples : int
        Number of proposal samples.
    scale : float
        Overdispersion factor: proposal covariance = scale² × cov_phi.
        Values > 1 broaden the proposal to cover the true posterior tails.
    seed : int
        Random seed.

    Returns
    -------
    theta_samples : (n_samples, ndim) array
        Samples in θ-space.
    weights : (n_samples,) array
        Normalised importance weights.  Σ weights = 1.
    n_eff : float
        Effective sample size (1 / Σ w²).
    """
    phi_mean = result['phi_mean']
    cov_phi = result['cov_phi']
    lo_np = np.array(lo, dtype=np.float64)
    hi_np = np.array(hi, dtype=np.float64)

    cov_proposal = scale ** 2 * cov_phi

    rng = np.random.default_rng(seed)
    phi_samples = rng.multivariate_normal(phi_mean, cov_proposal,
                                          size=n_samples)

    # Transform to θ-space
    s = expit(phi_samples)
    theta_samples = lo_np + (hi_np - lo_np) * s

    # Evaluate true log-likelihood at each sample
    logl_jit = jax.jit(logl)
    logl_vals = np.empty(n_samples)
    for k in range(n_samples):
        logl_vals[k] = float(logl_jit(jnp.array(theta_samples[k])))

    # Log-Jacobian: log |dθ/dφ| = Σ log((hi-lo) × s × (1-s))
    log_jac = np.sum(np.log((hi_np - lo_np) * s * (1 - s)), axis=1)

    # Log target density in φ-space (flat prior on θ)
    log_target = logl_vals + log_jac

    # Log proposal density in φ-space (Gaussian)
    cov_inv = np.linalg.inv(cov_proposal)
    dphi = phi_samples - phi_mean
    log_proposal = -0.5 * np.sum(dphi @ cov_inv * dphi, axis=1)

    # Log importance weights
    log_w = log_target - log_proposal
    log_w -= np.max(log_w)  # numerical stability
    weights = np.exp(log_w)
    weights /= weights.sum()

    n_eff = 1.0 / np.sum(weights ** 2)

    return theta_samples, weights, n_eff


def profile_rn_A(logl, theta_mle, pulsar_idx, lo, hi, A_grid,
                 free_indices=None):
    """Profile log-likelihood for one pulsar's rn_log10_A.

    For each value in A_grid, fixes A_rn for the given pulsar and
    re-optimises a small set of free parameters (by default CRN A/γ
    and the pulsar's own γ_rn).

    Parameters
    ----------
    logl : callable (JAX)
    theta_mle : 1-D array, joint MLE
    pulsar_idx : int (0-based pulsar index)
    lo, hi : bounds lists
    A_grid : 1-D array of log10_A values to sweep
    free_indices : list of int or None
        Indices into theta to re-optimise.
        Default = [0, 1, idx_gamma_rn].

    Returns
    -------
    profile_vals : (len(A_grid),) array of maximised log L values.
    """
    from scipy.optimize import minimize as sp_min

    idx_A = 2 + 5 * pulsar_idx
    idx_gamma = idx_A + 1

    if free_indices is None:
        free_indices = [0, 1, idx_gamma]

    lo_arr = np.array(lo, dtype=np.float64)
    hi_arr = np.array(hi, dtype=np.float64)
    theta_base = np.array(theta_mle, dtype=np.float64)

    profile_vals = np.empty(len(A_grid))
    logl_jit = jax.jit(logl)

    for g, A_val in enumerate(A_grid):
        theta_fixed = theta_base.copy()
        theta_fixed[idx_A] = A_val

        x0 = np.array([theta_fixed[i] for i in free_indices])
        lo_f = np.array([lo_arr[i] for i in free_indices])
        hi_f = np.array([hi_arr[i] for i in free_indices])

        def neg_logl(x):
            theta = theta_fixed.copy()
            for k, i in enumerate(free_indices):
                theta[i] = x[k]
            return -float(logl_jit(jnp.array(theta)))

        res = sp_min(neg_logl, x0, method='L-BFGS-B',
                     bounds=list(zip(lo_f, hi_f)),
                     options={'maxiter': 200, 'ftol': 1e-10})
        profile_vals[g] = -res.fun

    return profile_vals


def sample_profile_rn(logl, result, lo, hi, psrs, n_samples=5000,
                      n_grid=60, seed=42):
    """Sample from corrected posterior using profile-based per-pulsar RN.

    Well-constrained params (CRN, WN, ECORR) are sampled from the
    Laplace Gaussian.  Per-pulsar rn_log10_A is sampled from its
    1-D profile likelihood conditional on the other MLE values.
    Per-pulsar rn_gamma is sampled from the Laplace marginal.

    Parameters
    ----------
    logl : callable (JAX)
    result : dict from laplace_fit
    lo, hi : bounds lists
    psrs : list of pulsars (for counting)
    n_samples : int
    n_grid : int, grid fineness for A_rn profile
    seed : int

    Returns
    -------
    theta_samples : (n_samples, ndim) array
    """
    n_psr = len(psrs)
    theta_mle = np.array(result['theta_mean'])
    phi_mean = result['phi_mean']
    cov_phi = result['cov_phi']
    lo_np = np.array(lo, dtype=np.float64)
    hi_np = np.array(hi, dtype=np.float64)

    # 1. Compute profile for each pulsar's A_rn
    A_grid = np.linspace(lo_np[2] + 0.5, hi_np[2] - 0.5, n_grid)
    profiles = []
    for ip in range(n_psr):
        pv = profile_rn_A(logl, theta_mle, ip, lo, hi, A_grid)
        profiles.append(pv)

    # 2. Sample all params from Laplace Gaussian
    rng = np.random.default_rng(seed)
    phi_samp = rng.multivariate_normal(phi_mean, cov_phi, size=n_samples)
    theta_samp = lo_np + (hi_np - lo_np) * expit(phi_samp)

    # 3. Replace per-pulsar A_rn with profile-based samples
    for ip in range(n_psr):
        idx_A = 2 + 5 * ip
        pv = profiles[ip]
        # Convert profile to 1-D probability on the grid
        log_p = pv - pv.max()
        prob = np.exp(log_p)
        prob /= prob.sum()
        # Sample from this discrete distribution
        A_samples = rng.choice(A_grid, size=n_samples, p=prob)
        theta_samp[:, idx_A] = A_samples

    return theta_samp


def plot_corner_comparison(nuts_samples, laplace_samples, truths=None,
                           labels=None, title=None, figsize=None):
    """Corner plot comparing NUTS chains vs Laplace Gaussian posterior.

    Parameters
    ----------
    nuts_samples : (n_samples, ndim) array
    laplace_samples : (n_samples, ndim) array
    truths : array-like or None
        Injected values (black dashed lines / crosses).
    labels : list of str or None
    title : str or None
    figsize : tuple or None (auto-scaled from ndim)
    """
    ndim = nuts_samples.shape[1]
    if figsize is None:
        sz = max(8, 2.5 * ndim)
        figsize = (sz, sz)

    fig, axes = plt.subplots(ndim, ndim, figsize=figsize)
    if ndim == 1:
        axes = np.array([[axes]])

    for i in range(ndim):
        for j in range(ndim):
            ax = axes[i, j]
            if j > i:
                ax.set_visible(False)
                continue

            if i == j:
                ax.hist(nuts_samples[:, i], bins=40, density=True, alpha=0.5,
                        color='C0', label='NUTS', histtype='stepfilled')
                ax.hist(laplace_samples[:, i], bins=40, density=True, alpha=0.5,
                        color='C1', label='Laplace', histtype='stepfilled')
                if truths is not None and truths[i] is not None:
                    ax.axvline(truths[i], color='k', ls='--', lw=1.5)
                if i == 0:
                    ax.legend(fontsize=7, loc='upper right')
                ax.set_yticks([])
            else:
                ax.scatter(nuts_samples[:, j], nuts_samples[:, i],
                           s=1, alpha=0.15, color='C0', rasterized=True)
                mu_l = np.mean(laplace_samples[:, [j, i]], axis=0)
                cov_ij = np.cov(laplace_samples[:, [j, i]], rowvar=False)
                eigvals, eigvecs = np.linalg.eigh(cov_ij)
                angle = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))
                for nsig, ls in [(1, '-'), (2, '--')]:
                    w = 2 * nsig * np.sqrt(eigvals[0])
                    h = 2 * nsig * np.sqrt(eigvals[1])
                    ell = Ellipse(xy=mu_l, width=w, height=h, angle=angle,
                                  edgecolor='C1', facecolor='none', lw=1.5, ls=ls)
                    ax.add_patch(ell)
                if truths is not None:
                    tj, ti = truths[j], truths[i]
                    if tj is not None and ti is not None:
                        ax.plot(tj, ti, 'k+', ms=10, mew=2)

            if i == ndim - 1:
                lbl = labels[j] if labels else f'θ_{j}'
                ax.set_xlabel(lbl, fontsize=10)
            else:
                ax.set_xticklabels([])
            if j == 0 and i != j:
                lbl = labels[i] if labels else f'θ_{i}'
                ax.set_ylabel(lbl, fontsize=10)
            elif j != 0:
                ax.set_yticklabels([])

    if title:
        fig.suptitle(title, fontsize=13, y=1.01)
    fig.tight_layout()
    return fig
