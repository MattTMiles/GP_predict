"""Diagnostics for CARMA fits: root extraction, PSD, comparisons."""

import numpy as np

YR = 365.25 * 86400.0


# ---------------------------------------------------------------------------
# Root extraction
# ---------------------------------------------------------------------------

def extract_ar_roots(p, q, theta_mean, tspan_yr=1.0):
    """Extract AR polynomial roots from fitted CARMA parameters.

    Parameters
    ----------
    p, q : int
    theta_mean : array  MLE parameter vector
    tspan_yr : float   data span in years

    Returns
    -------
    roots : list of dicts with keys:
        'type' : 'real' or 'complex'
        'tau_yr'  : relaxation time in years
        'f_osc_yr': oscillation frequency (yr^{-1}), only for complex roots
        'Q'    : quality factor, only for complex roots
    """
    from .kernels import CARMA_CONFIGS
    cfg = CARMA_CONFIGS[(p, q)]
    kind = cfg['kind']
    theta = np.asarray(theta_mean)
    result = []

    if kind == 'exp':
        tau_frac = 10.0 ** theta[0]
        result.append({'type': 'real', 'tau_yr': tau_frac * tspan_yr})
        return result

    def _add_osc_roots(lt, lQ):
        tau_frac = 10.0 ** lt
        Q = np.exp(lQ)
        c1 = 1.0 / tau_frac
        c0 = (Q / tau_frac) ** 2
        disc = c1**2 - 4 * c0
        if disc >= 0:
            for s_sign in [1, -1]:
                s = (-c1 + s_sign * np.sqrt(disc)) / 2
                result.append({'type': 'real',
                                'tau_yr': -tspan_yr / s if s != 0 else np.inf})
        else:
            re = -c1 / 2
            im = np.sqrt(-disc) / 2
            tau_decay_yr = -tspan_yr / re
            f_osc_yr = im / (2 * np.pi) / tspan_yr
            Q_fit = np.sqrt(c0) / c1
            result.append({'type': 'complex',
                            'tau_yr': tau_decay_yr,
                            'f_osc_yr': f_osc_yr,
                            'Q': Q_fit})

    if kind == 'carma2':
        _add_osc_roots(theta[0], theta[1])

    elif kind == 'carma2+exp':
        _add_osc_roots(theta[0], theta[1])
        tau_ou = 10.0 ** theta[4]
        result.append({'type': 'real', 'tau_yr': tau_ou * tspan_yr})

    elif kind == 'carma2x2':
        _add_osc_roots(theta[0], theta[1])
        _add_osc_roots(theta[4], theta[5])

    return result


def print_roots(roots):
    """Pretty-print root information."""
    for r in roots:
        if r['type'] == 'real':
            print(f"  Real pole:    tau = {r['tau_yr']:.3f} yr")
        else:
            print(f"  Complex pair: tau = {r['tau_yr']:.3f} yr, "
                  f"f_osc = {r['f_osc_yr']:.4f} yr^-1, Q = {r['Q']:.2f}")


# ---------------------------------------------------------------------------
# CARMA PSD
# ---------------------------------------------------------------------------

def carma_psd(p, q, theta_mean, freqs_yr, tspan_yr):
    """Compute one-sided CARMA PSD at given frequencies.

    For sum kernels (p=3,4), PSDs of components are added.

    Returns
    -------
    psd : array  one-sided PSD in s^2 yr
    """
    from .kernels import CARMA_CONFIGS, _MA_EPS
    cfg = CARMA_CONFIGS[(p, q)]
    kind = cfg['kind']
    theta = np.asarray(theta_mean)
    freqs_yr = np.asarray(freqs_yr)

    if kind == 'exp':
        tau_frac = 10.0 ** theta[0]
        sigma    = 10.0 ** theta[1]
        # OU PSD: sigma^2 * 2*tau / (1 + (2*pi*f*tau)^2), in normalised units
        # Physical: multiply by T_span (from normalised to physical freq), then /T_span for 1-sided
        omega = 2 * np.pi * freqs_yr * tspan_yr  # normalised angular freq
        psd_norm = sigma**2 * 2 * tau_frac / (1 + (tau_frac * omega)**2)
        return 2.0 * psd_norm / tspan_yr

    def _psd_carma2(lt, lQ, ma_raw, log10_sigma, freqs_yr):
        tau_frac = 10.0 ** lt
        Q = np.exp(lQ)
        sigma = 10.0 ** log10_sigma
        c1 = 1.0 / tau_frac
        c0 = (Q / tau_frac) ** 2
        alpha_poly = np.array([c0, c1, 1.0])  # ascending

        if len(ma_raw) == 0:
            beta_poly = np.array([1.0])
        else:
            ma_s = ma_raw + _MA_EPS * np.sign(ma_raw + 1e-12)
            beta_poly = _build_ma_poly(ma_s)

        omega_norm = 2 * np.pi * freqs_yr * tspan_yr
        psd = np.zeros_like(omega_norm)
        for k, w in enumerate(omega_norm):
            s = 1j * w
            av = np.polyval(alpha_poly[::-1], s)
            bv = np.polyval(beta_poly[::-1], s)
            psd[k] = sigma**2 * abs(bv)**2 / abs(av)**2
        return 2.0 * psd / tspan_yr

    if kind == 'carma2':
        n_ma = cfg['n_ma']
        ma = theta[2:2 + n_ma]
        return _psd_carma2(theta[0], theta[1], ma, theta[2 + n_ma], freqs_yr)

    if kind == 'carma2+exp':
        psd1 = _psd_carma2(theta[0], theta[1], theta[2:3], theta[3], freqs_yr)
        # OU part
        tau_ou = 10.0 ** theta[4]
        sig_ou = 10.0 ** theta[5]
        omega = 2 * np.pi * freqs_yr * tspan_yr
        psd2 = 2.0 * sig_ou**2 * 2 * tau_ou / (1 + (tau_ou * omega)**2) / tspan_yr
        return psd1 + psd2

    if kind == 'carma2x2':
        psd1 = _psd_carma2(theta[0], theta[1], theta[2:3], theta[3], freqs_yr)
        psd2 = _psd_carma2(theta[4], theta[5], theta[6:7], theta[7], freqs_yr)
        return psd1 + psd2

    raise ValueError(f'Unknown kind {kind!r}')


def _build_ma_poly(ma_coeffs):
    """Build MA polynomial from raw coefficients."""
    n = len(ma_coeffs)
    poly = np.array([1.0])
    i = 0
    while i < n:
        if i + 1 < n:
            quad = np.array([ma_coeffs[i], ma_coeffs[i+1], 1.0])
            poly = np.polymul(poly, quad)
            i += 2
        else:
            lin = np.array([ma_coeffs[i], 1.0])
            poly = np.polymul(poly, lin)
            i += 1
    return poly


# ---------------------------------------------------------------------------
# Comparison: CARMA vs Fourier
# ---------------------------------------------------------------------------

def compare_carma_fourier(p, q, carma_theta, carma_logl_max,
                           fourier_logl_max, freqs_yr, tspan_yr,
                           n_params_carma, n_params_fourier, n_data):
    """Compare CARMA and Fourier fits."""
    delta_logl = carma_logl_max - fourier_logl_max
    psd = carma_psd(p, q, carma_theta, freqs_yr, tspan_yr)

    bic_c = bic(carma_logl_max, n_params_carma, n_data)
    bic_f = bic(fourier_logl_max, n_params_fourier, n_data)

    return {
        'delta_logl': delta_logl,
        'bic_carma': bic_c,
        'bic_fourier': bic_f,
        'delta_bic': bic_c - bic_f,
        'n_params_carma': n_params_carma,
        'n_params_fourier': n_params_fourier,
        'psd_carma': psd,
        'freqs_yr': freqs_yr,
    }


def bic(logl_max, n_params, n_data):
    """Bayesian Information Criterion: -2 logL + k log N."""
    return -2 * logl_max + n_params * np.log(n_data)


def fit_powerlaw_to_psd(freqs_yr, psd_s2_yr, tspan_yr):
    """Fit a power-law PSD to extract (log10_A, gamma) in PTA convention.

    PTA convention: P(f) [s² yr] = A² / (12π²) * (f·yr)^{-γ}

    Parameters
    ----------
    freqs_yr : array  frequencies in yr^{-1}
    psd_s2_yr : array  PSD in s² yr
    tspan_yr : float  (unused; kept for API consistency)

    Returns
    -------
    log10_A : float
    gamma : float
    """
    import math
    f = np.asarray(freqs_yr)
    P = np.asarray(psd_s2_yr)
    mask = P > 0
    logf = np.log10(f[mask])
    logP = np.log10(P[mask])

    A_mat = np.column_stack([np.ones_like(logf), logf])
    result = np.linalg.lstsq(A_mat, logP, rcond=None)
    intercept, slope = result[0]
    gamma = -slope
    log10_A = (intercept + math.log10(12 * math.pi**2)) / 2.0

    return float(log10_A), float(gamma)


# ---------------------------------------------------------------------------
# CARMA32Physical diagnostics
# ---------------------------------------------------------------------------

def carma32_psd(kernel, freqs_yr):
    """One-sided PSD of a CARMA32Physical kernel at given frequencies.

    Evaluates the CARMA(3,2) power spectral density analytically from the
    AR polynomial (derived from physical poles) and MA polynomial (β coefficients).

    The CARMA PSD formula (Kelly et al. 2014, eq. 7) is::

        S(f) = σ² |β(2πif)|² / |α(2πif)|²  × 2     (one-sided, f > 0)

    where:
        α(s) = s³ + a₂s² + a₁s + a₀   (AR polynomial, coefficients from poles)
        β(s) = 1 + β₁s + β₂s²          (MA polynomial)

    Parameters
    ----------
    kernel : CARMA32Physical
        A CARMA32Physical kernel instance.
    freqs_yr : array-like
        Frequencies in yr⁻¹ at which to evaluate the PSD.

    Returns
    -------
    psd : np.ndarray
        One-sided PSD in (units of σ)² × yr.
        For timing residuals in μs, σ is in μs and PSD is in μs² yr.
    """
    import jax.numpy as jnp
    import numpy as np

    freqs_yr = np.asarray(freqs_yr, dtype=float)
    # Retrieve physical parameters
    sigma = float(np.exp(kernel.log_sigma))
    b1 = float(kernel.beta1)
    b2 = float(kernel.beta2)

    # AR coefficients from poles
    lr, lp, lm = kernel._poles()
    lr = complex(lr); lp = complex(lp); lm = complex(lm)
    a2 = -(lr + lp + lm).real
    a1 = (lr*lp + lr*lm + lp*lm).real
    a0 = -(lr*lp*lm).real

    psd = np.zeros_like(freqs_yr)
    for k, f in enumerate(freqs_yr):
        s = 2j * np.pi * f
        alpha_val = s**3 + a2*s**2 + a1*s + a0
        beta_val  = 1.0 + b1*s + b2*s**2
        psd[k] = sigma**2 * abs(beta_val)**2 / abs(alpha_val)**2

    return 2.0 * psd   # one-sided


def carma32_local_power_law(kernel, f_low, f_high, n_pts=50):
    """Fit a local power-law PTA index to the CARMA32Physical PSD.

    Evaluates the PSD over [f_low, f_high] (in yr⁻¹) and fits a log-log
    power law::

        log₁₀ P(f) = intercept + slope × log₁₀(f)

    returning the spectral index γ = -slope and the PTA-convention amplitude::

        log₁₀ A = (intercept + log₁₀(12π²)) / 2

    This is useful for comparing CARMA fits with traditional power-law timing
    noise models (e.g., the PTA red-noise convention of Lentati et al. 2015).

    Parameters
    ----------
    kernel : CARMA32Physical
    f_low, f_high : float
        Frequency range in yr⁻¹ for local power-law fit.
    n_pts : int
        Number of log-spaced frequency points to use (default 50).

    Returns
    -------
    log10_A : float
        Log₁₀ of PTA red-noise amplitude (in same amplitude units as σ).
    gamma : float
        Spectral index γ (positive for red process, typically 3–7 for pulsars).
    """
    import math
    freqs = np.logspace(np.log10(f_low), np.log10(f_high), n_pts)
    psd   = carma32_psd(kernel, freqs)
    mask  = psd > 0
    logf  = np.log10(freqs[mask])
    logP  = np.log10(psd[mask])
    A_mat = np.column_stack([np.ones_like(logf), logf])
    intercept, slope = np.linalg.lstsq(A_mat, logP, rcond=None)[0]
    gamma    = -slope
    log10_A  = (intercept + math.log10(12 * math.pi**2)) / 2.0
    return float(log10_A), float(gamma)


def whiten_carma32(kernel, t_yr, y, yerr):
    """Whiten residuals using the CARMA32Physical GP model.

    Computes the whitened residuals::

        w = L⁻¹ (y − μ)

    where L Lᵀ = K + diag(yerr²) is the Cholesky factorisation of the GP
    covariance matrix.  Whitened residuals should be i.i.d. N(0,1) if the
    model is correct.

    Parameters
    ----------
    kernel : CARMA32Physical
    t_yr : array-like, shape (N,)
        Observation times in years.
    y : array-like, shape (N,)
        Observed values (e.g. timing residuals in μs).
    yerr : array-like, shape (N,)
        Measurement uncertainties (same units as y).

    Returns
    -------
    w : np.ndarray, shape (N,)
        Whitened residuals.  Under the correct model, these are i.i.d. N(0,1).
    logdet : float
        Log-determinant of the covariance matrix (2 × sum of log diag(L)).
        Useful for cross-checking the log-likelihood.
    """
    import jax.numpy as jnp
    import numpy as np
    import jax

    t_yr  = np.asarray(t_yr,  dtype=float)
    y     = np.asarray(y,     dtype=float)
    yerr  = np.asarray(yerr,  dtype=float)

    import jax.numpy as jnp

    # Build dense covariance matrix via vectorised kernel evaluation
    t_jax = jnp.array(t_yr)
    # kernel.evaluate(X1, X2) gives K(t1, t2) for scalar inputs
    # Vectorise over all pairs
    import jax
    K_fn = jax.vmap(jax.vmap(kernel.evaluate, (None, 0)), (0, None))
    K = np.array(K_fn(t_jax, t_jax))
    K += np.diag(yerr**2)

    L = np.linalg.cholesky(K)
    w = np.linalg.solve(L, y)
    logdet = 2.0 * np.sum(np.log(np.diag(L)))
    return w, float(logdet)
