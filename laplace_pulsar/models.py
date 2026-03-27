"""Model builders: define log-likelihood, bounds, and starts for each model type."""

import numpy as np
import jax.numpy as jnp
import discovery as ds
from discovery.signals import fourierbasis, fourierbasis_dm, fourierbasis_chrom


# ---------------------------------------------------------------------------
# Default bounds (matching discovery priors)
# ---------------------------------------------------------------------------
BOUNDS_A = (-20.0, -10.0)
BOUNDS_G = (1.0, 7.0)
BOUNDS_ALPHA = (2.5, 14.0)
BOUNDS_EFAC = (0.1, 10.0)
BOUNDS_LOG10_EQUAD = (-8.5, -5.0)
BOUNDS_LOG10_ECORR = (-8.5, -5.0)


# ---------------------------------------------------------------------------
# ECORR helpers
# ---------------------------------------------------------------------------

def _quantize(toas, dt=1.0):
    """Group TOAs into epoch bins separated by gaps > dt (days)."""
    isort = np.argsort(toas)
    bins = np.zeros(len(toas), dtype=np.int64)
    b, v = 0, toas.min()
    for j in isort:
        if toas[j] - v > dt:
            v = toas[j]
            b += 1
        bins[j] = b
    return bins


def _build_ecorr_umat(psr, backends):
    """Build per-backend epoch indicator U matrix and column masks.

    Returns (U, pmasks) where:
    - U: (N_toa, N_epochs_total) float64 binary indicator
    - pmasks: list of (N_epochs_total,) float64, one per backend
    """
    toas_np = np.asarray(psr.toas)
    flags = psr.backend_flags
    Umats = []
    for backend in backends:
        mask = np.array(flags == backend, dtype=np.float64)
        skip_bin0 = len(backends) > 1
        bins = _quantize(toas_np * mask, dt=1.0)
        first = 1 if skip_bin0 else 0
        Umats.append(
            np.vstack([bins == i for i in range(first, bins.max() + 1)]).T.astype(np.float64)
        )
    U = np.hstack(Umats)
    pmasks, cnt = [], 0
    for Um in Umats:
        z = np.zeros(U.shape[1], dtype=np.float64)
        z[cnt:cnt + Um.shape[1]] = 1.0
        pmasks.append(z)
        cnt += Um.shape[1]
    return U, pmasks


def _make_ecorr_phi_fn(pmasks):
    """Return a JIT-compatible function mapping log10_ecorr params to prior diagonal.

    theta_ecorr = [log10_ecorr_1, ..., log10_ecorr_B]
    Returns phi vector of length N_epochs_total.
    """
    pmasks_j = jnp.stack([jnp.array(p) for p in pmasks])  # (B, N_epochs)

    def ecorr_phi(theta_ecorr):
        return jnp.sum(10.0 ** (2.0 * theta_ecorr[:, None]) * pmasks_j, axis=0)

    return ecorr_phi


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def prepare_data(psr, components_rn=30, components_dm=0, components_chrom=0,
                 fref=1400.0, ecorr=False):
    """Build data dict for a pulsar with optional DM, chromatic, and ECORR bases.

    Parameters
    ----------
    psr : discovery.Pulsar
    components_rn : int
        Number of Fourier components for red noise.
    components_dm : int
        Number of Fourier components for DM noise (0 to omit).
    components_chrom : int
        Number of Fourier components for chromatic noise (0 to omit).
    fref : float
        Reference frequency for chromatic basis (MHz).
    ecorr : bool
        If True, build epoch indicator U matrix for ECORR.

    Returns
    -------
    dict with basis matrices, frequencies, and metadata.
    """
    Tspan = ds.getspan([psr])
    dat = {
        'residuals': psr.residuals,
        'Tspan': Tspan,
        'K_rn': components_rn,
    }

    f_rn, df_rn, F_rn = fourierbasis(psr, components_rn, Tspan)
    dat.update(F_rn=F_rn, f_rn=f_rn, df_rn=df_rn)

    if components_dm > 0:
        f_dm, df_dm, F_dm = fourierbasis_dm(psr, components_dm, Tspan)
        dat.update(F_dm=F_dm, f_dm=f_dm, df_dm=df_dm, K_dm=components_dm)

    if components_chrom > 0:
        f_ch, df_ch, fmatfunc_ch = fourierbasis_chrom(
            psr, components_chrom, Tspan, fref=fref
        )
        F_ch_base = np.array(fmatfunc_ch(0.0))
        fnorm = np.array(fref / psr.freqs)
        dat.update(
            F_ch_base=F_ch_base, f_ch=f_ch, df_ch=df_ch,
            fnorm=fnorm, fref=fref, K_ch=components_chrom,
        )

    if ecorr:
        backends = _get_backends(psr)
        U, pmasks = _build_ecorr_umat(psr, backends)
        dat.update(U_ecorr=U, ecorr_pmasks=pmasks, ecorr_backends=backends,
                   K_ecorr=U.shape[1])

    return dat


def inject_signal(psr, params, components_rn=30, components_dm=0,
                  components_chrom=0, fref=1400.0, white_rms=1e-7, seed=42,
                  ecorr=False):
    """Inject synthetic noise into a pulsar and return data dict.

    Parameters
    ----------
    psr : discovery.Pulsar
    params : dict with keys like 'rn_log10_A', 'rn_gamma', 'dm_log10_A', etc.
        For ECORR, use 'log10_ecorr' (single value applied to all epochs).
    ecorr : bool
        If True, build U matrix and optionally inject ECORR jitter.
    """
    rng = np.random.RandomState(seed)
    psr.residuals = np.zeros_like(psr.toas)

    # Temporarily set flat toaerrs for injection, restore original after
    orig_toaerrs = psr.toaerrs.copy()
    psr.toaerrs = np.full_like(psr.toas, white_rms, dtype=np.float64)

    dat = prepare_data(psr, components_rn, components_dm, components_chrom, fref,
                       ecorr=ecorr)
    signal = np.zeros(len(psr.toas))

    # Red noise
    phi_rn = np.array(ds.powerlaw(
        dat['f_rn'], dat['df_rn'], params['rn_log10_A'], params['rn_gamma']
    ))
    coeffs = rng.randn(2 * components_rn) * np.sqrt(phi_rn)
    signal += dat['F_rn'] @ coeffs

    # DM noise
    if components_dm > 0 and 'dm_log10_A' in params:
        phi_dm = np.array(ds.powerlaw(
            dat['f_dm'], dat['df_dm'], params['dm_log10_A'], params['dm_gamma']
        ))
        coeffs = rng.randn(2 * components_dm) * np.sqrt(phi_dm)
        signal += dat['F_dm'] @ coeffs

    # Chromatic noise
    if components_chrom > 0 and 'ch_log10_A' in params:
        alpha = params['ch_alpha']
        F_ch = dat['F_ch_base'] * dat['fnorm'][:, None] ** alpha
        phi_ch = np.array(ds.powerlaw(
            dat['f_ch'], dat['df_ch'], params['ch_log10_A'], params['ch_gamma']
        ))
        coeffs = rng.randn(2 * components_chrom) * np.sqrt(phi_ch)
        signal += F_ch @ coeffs

    # ECORR jitter
    if ecorr and 'log10_ecorr' in params:
        U = dat['U_ecorr']
        ecorr_val = 10.0 ** params['log10_ecorr']
        jitter = rng.randn(U.shape[1]) * ecorr_val
        signal += U @ jitter

    white = rng.randn(len(psr.toas)) * white_rms
    dat['residuals'] = signal + white

    # Restore original toaerrs so callers don't see mutation
    psr.toaerrs = orig_toaerrs
    return dat


# ---------------------------------------------------------------------------
# Helper: Woodbury log-likelihood kernel
# ---------------------------------------------------------------------------

def _woodbury_logl(y, Nm1, ldN, F, phi_spec, N):
    """Marginalized log-likelihood via Woodbury identity.

    L = -0.5 [N ln2π + ln|N| + ln|Φ| + ln|Σ| + y^T N^{-1} y - (F^T N^{-1} y)^T Σ^{-1} (F^T N^{-1} y)]
    where Σ = Φ^{-1} + F^T N^{-1} F.
    """
    Nm1F = F * Nm1[:, None]
    FtNF = Nm1F.T @ F
    FtNy = Nm1F.T @ y
    ytNy = jnp.sum(y ** 2 * Nm1)

    Sigma = jnp.diag(1.0 / phi_spec) + FtNF
    cfS = jnp.linalg.cholesky(Sigma)
    v = jax.scipy.linalg.cho_solve((cfS, True), FtNy)

    return -0.5 * (
        N * jnp.log(2 * jnp.pi) + ldN
        + jnp.sum(jnp.log(phi_spec))
        + 2 * jnp.sum(jnp.log(jnp.diag(cfS)))
        + ytNy - FtNy @ v
    )


import jax


# ---------------------------------------------------------------------------
# Model: RN only (2 params)
# ---------------------------------------------------------------------------

_RN_STARTS = [
    [-17, 4], [-12, 4], [-15, 2], [-15, 6],
]


def model_rn(psr, dat):
    """Build log-likelihood and metadata for RN-only model.

    Returns (logl, lo, hi, starts, param_names).
    """
    F_j = jnp.array(dat['F_rn'])
    f_j = jnp.array(dat['f_rn'])
    df_j = jnp.array(dat['df_rn'])
    y_j = jnp.array(dat['residuals'])
    wvar_j = jnp.array(psr.toaerrs ** 2)
    N = len(psr.toas)

    # Precompute (fixed white noise)
    Nm1 = 1.0 / wvar_j
    ldN = jnp.sum(jnp.log(wvar_j))
    Nm1F = F_j * Nm1[:, None]
    FtNF = Nm1F.T @ F_j
    FtNy = Nm1F.T @ y_j
    ytNy = jnp.sum(y_j ** 2 * Nm1)

    def logl(theta):
        phi_spec = ds.powerlaw(f_j, df_j, theta[0], theta[1])
        Sigma = jnp.diag(1.0 / phi_spec) + FtNF
        cfS = jnp.linalg.cholesky(Sigma)
        v = jax.scipy.linalg.cho_solve((cfS, True), FtNy)
        return -0.5 * (
            N * jnp.log(2 * jnp.pi) + ldN
            + jnp.sum(jnp.log(phi_spec))
            + 2 * jnp.sum(jnp.log(jnp.diag(cfS)))
            + ytNy - FtNy @ v
        )

    lo = [BOUNDS_A[0], BOUNDS_G[0]]
    hi = [BOUNDS_A[1], BOUNDS_G[1]]
    names = ['rn_log10_A', 'rn_gamma']
    return logl, lo, hi, _RN_STARTS, names


# ---------------------------------------------------------------------------
# Model: RN + DM (4 params)
# ---------------------------------------------------------------------------

_RNDM_STARTS = [
    [-17, 4, -17, 3], [-17, 4, -12, 3],
    [-12, 4, -17, 3], [-12, 4, -12, 3],
]


def model_rn_dm(psr, dat):
    """RN + DM noise (4 params)."""
    F_rn_j = jnp.array(dat['F_rn'])
    F_dm_j = jnp.array(dat['F_dm'])
    F_j = jnp.hstack([F_rn_j, F_dm_j])
    f_rn_j = jnp.array(dat['f_rn'])
    df_rn_j = jnp.array(dat['df_rn'])
    f_dm_j = jnp.array(dat['f_dm'])
    df_dm_j = jnp.array(dat['df_dm'])
    y_j = jnp.array(dat['residuals'])
    wvar_j = jnp.array(psr.toaerrs ** 2)
    N = len(psr.toas)

    Nm1 = 1.0 / wvar_j
    ldN = jnp.sum(jnp.log(wvar_j))
    Nm1F = F_j * Nm1[:, None]
    FtNF = Nm1F.T @ F_j
    FtNy = Nm1F.T @ y_j
    ytNy = jnp.sum(y_j ** 2 * Nm1)

    def logl(theta):
        phi_rn = ds.powerlaw(f_rn_j, df_rn_j, theta[0], theta[1])
        phi_dm = ds.powerlaw(f_dm_j, df_dm_j, theta[2], theta[3])
        phi_spec = jnp.concatenate([phi_rn, phi_dm])
        Sigma = jnp.diag(1.0 / phi_spec) + FtNF
        cfS = jnp.linalg.cholesky(Sigma)
        v = jax.scipy.linalg.cho_solve((cfS, True), FtNy)
        return -0.5 * (
            N * jnp.log(2 * jnp.pi) + ldN
            + jnp.sum(jnp.log(phi_spec))
            + 2 * jnp.sum(jnp.log(jnp.diag(cfS)))
            + ytNy - FtNy @ v
        )

    lo = [BOUNDS_A[0], BOUNDS_G[0], BOUNDS_A[0], BOUNDS_G[0]]
    hi = [BOUNDS_A[1], BOUNDS_G[1], BOUNDS_A[1], BOUNDS_G[1]]
    names = ['rn_log10_A', 'rn_gamma', 'dm_log10_A', 'dm_gamma']
    return logl, lo, hi, _RNDM_STARTS, names


# ---------------------------------------------------------------------------
# Model: RN + chromatic with variable α (5 params)
# ---------------------------------------------------------------------------

_RNCHROM_STARTS = [
    [-17, 4, -17, 3, 4.0], [-17, 4, -12, 3, 4.0],
    [-12, 4, -17, 3, 4.0], [-12, 4, -12, 3, 4.0],
    [-17, 4, -17, 3, 8.0], [-17, 4, -12, 3, 8.0],
    [-12, 4, -17, 3, 8.0], [-12, 4, -12, 3, 8.0],
]


def model_rn_chrom(psr, dat):
    """RN + chromatic noise with variable α (5 params)."""
    F_rn_j = jnp.array(dat['F_rn'])
    F_ch_base_j = jnp.array(dat['F_ch_base'])
    fnorm_j = jnp.array(dat['fnorm'])
    f_rn_j = jnp.array(dat['f_rn'])
    df_rn_j = jnp.array(dat['df_rn'])
    f_ch_j = jnp.array(dat['f_ch'])
    df_ch_j = jnp.array(dat['df_ch'])
    y_j = jnp.array(dat['residuals'])
    wvar_j = jnp.array(psr.toaerrs ** 2)
    N = len(psr.toas)

    Nm1 = 1.0 / wvar_j
    ldN = jnp.sum(jnp.log(wvar_j))
    ytNy = jnp.sum(y_j ** 2 * Nm1)
    Nm1F_rn = F_rn_j * Nm1[:, None]
    FtNF_rn_rn = Nm1F_rn.T @ F_rn_j
    FtNy_rn = Nm1F_rn.T @ y_j

    K_rn = F_rn_j.shape[1]

    def logl(theta):
        F_ch = F_ch_base_j * fnorm_j[:, None] ** theta[4]
        Nm1F_ch = F_ch * Nm1[:, None]
        FtNF_rn_ch = Nm1F_rn.T @ F_ch
        FtNF_ch_ch = Nm1F_ch.T @ F_ch
        FtNy_ch = Nm1F_ch.T @ y_j
        K_ch = F_ch.shape[1]
        FtNF = jnp.zeros((K_rn + K_ch, K_rn + K_ch))
        FtNF = FtNF.at[:K_rn, :K_rn].set(FtNF_rn_rn)
        FtNF = FtNF.at[:K_rn, K_rn:].set(FtNF_rn_ch)
        FtNF = FtNF.at[K_rn:, :K_rn].set(FtNF_rn_ch.T)
        FtNF = FtNF.at[K_rn:, K_rn:].set(FtNF_ch_ch)
        FtNy_full = jnp.concatenate([FtNy_rn, FtNy_ch])

        phi_rn = ds.powerlaw(f_rn_j, df_rn_j, theta[0], theta[1])
        phi_ch = ds.powerlaw(f_ch_j, df_ch_j, theta[2], theta[3])
        phi_spec = jnp.concatenate([phi_rn, phi_ch])

        Sigma = jnp.diag(1.0 / phi_spec) + FtNF
        cfS = jnp.linalg.cholesky(Sigma)
        v = jax.scipy.linalg.cho_solve((cfS, True), FtNy_full)
        return -0.5 * (
            N * jnp.log(2 * jnp.pi) + ldN
            + jnp.sum(jnp.log(phi_spec))
            + 2 * jnp.sum(jnp.log(jnp.diag(cfS)))
            + ytNy - FtNy_full @ v
        )

    lo = [BOUNDS_A[0], BOUNDS_G[0], BOUNDS_A[0], BOUNDS_G[0], BOUNDS_ALPHA[0]]
    hi = [BOUNDS_A[1], BOUNDS_G[1], BOUNDS_A[1], BOUNDS_G[1], BOUNDS_ALPHA[1]]
    names = ['rn_log10_A', 'rn_gamma', 'ch_log10_A', 'ch_gamma', 'ch_alpha']
    return logl, lo, hi, _RNCHROM_STARTS, names


# ---------------------------------------------------------------------------
# White noise helpers
# ---------------------------------------------------------------------------

def _get_backends(psr):
    """Get sorted unique backend flags for a pulsar."""
    flags = psr.backend_flags
    return sorted(b for b in set(flags) if b != '')


def _build_backend_masks(psr, backends):
    """Build boolean masks for each backend, as JAX arrays."""
    flags = psr.backend_flags
    return [jnp.array(flags == b, dtype=jnp.float64) for b in backends]


def _make_white_noise_fn(toaerrs2, masks):
    """Return a function that computes the white noise variance vector.

    N_i = EFAC_b^2 * (σ_i^2 + 10^(2 * log10_EQUAD_b))  for TOA i in backend b.

    theta_wn = [efac_1, ..., efac_B, log10_eq_1, ..., log10_eq_B]
    """
    n_backends = len(masks)
    masks_j = jnp.stack(masks)        # (B, N_TOA)
    toaerrs2_j = jnp.array(toaerrs2)  # (N_TOA,)

    def white_noise(theta_wn):
        efac2 = theta_wn[:n_backends] ** 2
        equad2 = 10.0 ** (2.0 * theta_wn[n_backends:])
        # (B, N_TOA): efac^2 * (σ^2 + equad^2) per backend
        per_backend = efac2[:, None] * (toaerrs2_j[None, :] + equad2[:, None])
        return jnp.sum(masks_j * per_backend, axis=0)

    return white_noise


def _wn_starts(n_backends):
    """Generate starting points for white noise params."""
    # EFAC near 1, log10_EQUAD near -7 (middle of range)
    efacs = [1.0] * n_backends
    equads = [-7.0] * n_backends
    return efacs + equads


# ---------------------------------------------------------------------------
# Model: RN + white noise (2 + 2B params)
# ---------------------------------------------------------------------------

def model_rn_wn(psr, dat):
    """RN + per-backend EFAC/EQUAD.

    θ = [RN_A, RN_γ, EFAC_1, ..., EFAC_B, log10_EQ_1, ..., log10_EQ_B]
    """
    backends = _get_backends(psr)
    n_b = len(backends)
    masks = _build_backend_masks(psr, backends)
    white_fn = _make_white_noise_fn(psr.toaerrs ** 2, masks)

    F_j = jnp.array(dat['F_rn'])
    f_j = jnp.array(dat['f_rn'])
    df_j = jnp.array(dat['df_rn'])
    y_j = jnp.array(dat['residuals'])
    N = len(psr.toas)

    def logl(theta):
        # White noise from EFAC/EQUAD
        wvar = white_fn(theta[2:])
        Nm1 = 1.0 / wvar
        ldN = jnp.sum(jnp.log(wvar))
        ytNy = jnp.sum(y_j ** 2 * Nm1)
        Nm1F = F_j * Nm1[:, None]
        FtNF = Nm1F.T @ F_j
        FtNy = Nm1F.T @ y_j

        phi_spec = ds.powerlaw(f_j, df_j, theta[0], theta[1])
        Sigma = jnp.diag(1.0 / phi_spec) + FtNF
        cfS = jnp.linalg.cholesky(Sigma)
        v = jax.scipy.linalg.cho_solve((cfS, True), FtNy)
        return -0.5 * (
            N * jnp.log(2 * jnp.pi) + ldN
            + jnp.sum(jnp.log(phi_spec))
            + 2 * jnp.sum(jnp.log(jnp.diag(cfS)))
            + ytNy - FtNy @ v
        )

    lo = [BOUNDS_A[0], BOUNDS_G[0]] + [BOUNDS_EFAC[0]] * n_b + [BOUNDS_LOG10_EQUAD[0]] * n_b
    hi = [BOUNDS_A[1], BOUNDS_G[1]] + [BOUNDS_EFAC[1]] * n_b + [BOUNDS_LOG10_EQUAD[1]] * n_b
    wn_start = _wn_starts(n_b)
    starts = [
        [-17, 4] + wn_start,
        [-12, 4] + wn_start,
        [-15, 2] + wn_start,
        [-15, 6] + wn_start,
    ]
    names = ['rn_log10_A', 'rn_gamma']
    names += [f'{b}_efac' for b in backends]
    names += [f'{b}_log10_equad' for b in backends]
    return logl, lo, hi, starts, names


# ---------------------------------------------------------------------------
# Model: RN + DM + white noise (4 + 2B params)
# ---------------------------------------------------------------------------

def model_rn_dm_wn(psr, dat):
    """RN + DM + per-backend EFAC/EQUAD."""
    backends = _get_backends(psr)
    n_b = len(backends)
    masks = _build_backend_masks(psr, backends)
    white_fn = _make_white_noise_fn(psr.toaerrs ** 2, masks)

    F_rn_j = jnp.array(dat['F_rn'])
    F_dm_j = jnp.array(dat['F_dm'])
    F_j = jnp.hstack([F_rn_j, F_dm_j])
    f_rn_j = jnp.array(dat['f_rn'])
    df_rn_j = jnp.array(dat['df_rn'])
    f_dm_j = jnp.array(dat['f_dm'])
    df_dm_j = jnp.array(dat['df_dm'])
    y_j = jnp.array(dat['residuals'])
    N = len(psr.toas)

    def logl(theta):
        wvar = white_fn(theta[4:])
        Nm1 = 1.0 / wvar
        ldN = jnp.sum(jnp.log(wvar))
        ytNy = jnp.sum(y_j ** 2 * Nm1)
        Nm1F = F_j * Nm1[:, None]
        FtNF = Nm1F.T @ F_j
        FtNy = Nm1F.T @ y_j

        phi_rn = ds.powerlaw(f_rn_j, df_rn_j, theta[0], theta[1])
        phi_dm = ds.powerlaw(f_dm_j, df_dm_j, theta[2], theta[3])
        phi_spec = jnp.concatenate([phi_rn, phi_dm])
        Sigma = jnp.diag(1.0 / phi_spec) + FtNF
        cfS = jnp.linalg.cholesky(Sigma)
        v = jax.scipy.linalg.cho_solve((cfS, True), FtNy)
        return -0.5 * (
            N * jnp.log(2 * jnp.pi) + ldN
            + jnp.sum(jnp.log(phi_spec))
            + 2 * jnp.sum(jnp.log(jnp.diag(cfS)))
            + ytNy - FtNy @ v
        )

    wn_start = _wn_starts(n_b)
    lo = ([BOUNDS_A[0], BOUNDS_G[0], BOUNDS_A[0], BOUNDS_G[0]]
          + [BOUNDS_EFAC[0]] * n_b + [BOUNDS_LOG10_EQUAD[0]] * n_b)
    hi = ([BOUNDS_A[1], BOUNDS_G[1], BOUNDS_A[1], BOUNDS_G[1]]
          + [BOUNDS_EFAC[1]] * n_b + [BOUNDS_LOG10_EQUAD[1]] * n_b)
    starts = [
        [-17, 4, -17, 3] + wn_start,
        [-17, 4, -12, 3] + wn_start,
        [-12, 4, -17, 3] + wn_start,
        [-12, 4, -12, 3] + wn_start,
    ]
    names = ['rn_log10_A', 'rn_gamma', 'dm_log10_A', 'dm_gamma']
    names += [f'{b}_efac' for b in backends]
    names += [f'{b}_log10_equad' for b in backends]
    return logl, lo, hi, starts, names


# ---------------------------------------------------------------------------
# Model: RN + chrom + white noise (5 + 2B params)
# ---------------------------------------------------------------------------

def model_rn_chrom_wn(psr, dat):
    """RN + chromatic(α) + per-backend EFAC/EQUAD."""
    backends = _get_backends(psr)
    n_b = len(backends)
    masks = _build_backend_masks(psr, backends)
    white_fn = _make_white_noise_fn(psr.toaerrs ** 2, masks)

    F_rn_j = jnp.array(dat['F_rn'])
    F_ch_base_j = jnp.array(dat['F_ch_base'])
    fnorm_j = jnp.array(dat['fnorm'])
    f_rn_j = jnp.array(dat['f_rn'])
    df_rn_j = jnp.array(dat['df_rn'])
    f_ch_j = jnp.array(dat['f_ch'])
    df_ch_j = jnp.array(dat['df_ch'])
    y_j = jnp.array(dat['residuals'])
    N = len(psr.toas)
    K_rn = F_rn_j.shape[1]

    def logl(theta):
        # White noise
        wvar = white_fn(theta[5:])
        Nm1 = 1.0 / wvar
        ldN = jnp.sum(jnp.log(wvar))
        ytNy = jnp.sum(y_j ** 2 * Nm1)

        # RN block (recomputed with variable N)
        Nm1F_rn = F_rn_j * Nm1[:, None]
        FtNF_rn_rn = Nm1F_rn.T @ F_rn_j
        FtNy_rn = Nm1F_rn.T @ y_j

        # Chrom block (α-dependent)
        F_ch = F_ch_base_j * fnorm_j[:, None] ** theta[4]
        Nm1F_ch = F_ch * Nm1[:, None]
        FtNF_rn_ch = Nm1F_rn.T @ F_ch
        FtNF_ch_ch = Nm1F_ch.T @ F_ch
        FtNy_ch = Nm1F_ch.T @ y_j

        K_ch = F_ch.shape[1]
        FtNF = jnp.zeros((K_rn + K_ch, K_rn + K_ch))
        FtNF = FtNF.at[:K_rn, :K_rn].set(FtNF_rn_rn)
        FtNF = FtNF.at[:K_rn, K_rn:].set(FtNF_rn_ch)
        FtNF = FtNF.at[K_rn:, :K_rn].set(FtNF_rn_ch.T)
        FtNF = FtNF.at[K_rn:, K_rn:].set(FtNF_ch_ch)
        FtNy_full = jnp.concatenate([FtNy_rn, FtNy_ch])

        phi_rn = ds.powerlaw(f_rn_j, df_rn_j, theta[0], theta[1])
        phi_ch = ds.powerlaw(f_ch_j, df_ch_j, theta[2], theta[3])
        phi_spec = jnp.concatenate([phi_rn, phi_ch])

        Sigma = jnp.diag(1.0 / phi_spec) + FtNF
        cfS = jnp.linalg.cholesky(Sigma)
        v = jax.scipy.linalg.cho_solve((cfS, True), FtNy_full)
        return -0.5 * (
            N * jnp.log(2 * jnp.pi) + ldN
            + jnp.sum(jnp.log(phi_spec))
            + 2 * jnp.sum(jnp.log(jnp.diag(cfS)))
            + ytNy - FtNy_full @ v
        )

    wn_start = _wn_starts(n_b)
    lo = ([BOUNDS_A[0], BOUNDS_G[0], BOUNDS_A[0], BOUNDS_G[0], BOUNDS_ALPHA[0]]
          + [BOUNDS_EFAC[0]] * n_b + [BOUNDS_LOG10_EQUAD[0]] * n_b)
    hi = ([BOUNDS_A[1], BOUNDS_G[1], BOUNDS_A[1], BOUNDS_G[1], BOUNDS_ALPHA[1]]
          + [BOUNDS_EFAC[1]] * n_b + [BOUNDS_LOG10_EQUAD[1]] * n_b)
    starts = [
        [-17, 4, -17, 3, 4.0] + wn_start,
        [-17, 4, -12, 3, 4.0] + wn_start,
        [-12, 4, -17, 3, 4.0] + wn_start,
        [-12, 4, -12, 3, 4.0] + wn_start,
        [-17, 4, -17, 3, 8.0] + wn_start,
        [-17, 4, -12, 3, 8.0] + wn_start,
        [-12, 4, -17, 3, 8.0] + wn_start,
        [-12, 4, -12, 3, 8.0] + wn_start,
    ]
    names = ['rn_log10_A', 'rn_gamma', 'ch_log10_A', 'ch_gamma', 'ch_alpha']
    names += [f'{b}_efac' for b in backends]
    names += [f'{b}_log10_equad' for b in backends]
    return logl, lo, hi, starts, names


# ---------------------------------------------------------------------------
# ECORR model variants: EFAC + EQUAD + ECORR
# ECORR U matrix is stacked into the Woodbury alongside Fourier bases.
# ---------------------------------------------------------------------------

def _wn_ecorr_starts(n_backends):
    """Starting points for EFAC + EQUAD + ECORR per backend."""
    return ([1.0] * n_backends
            + [-7.0] * n_backends
            + [-7.0] * n_backends)


# ---------------------------------------------------------------------------
# Model: RN + WN + ECORR (2 + 3B params)
# ---------------------------------------------------------------------------

def model_rn_wn_ecorr(psr, dat):
    """RN + per-backend EFAC/EQUAD/ECORR.

    θ = [RN_A, RN_γ, EFAC_1..B, log10_EQ_1..B, log10_ECORR_1..B]
    ECORR enters the Woodbury: F_full = [F_rn | U], Φ_full = [Φ_rn | Φ_ecorr].
    """
    backends = _get_backends(psr)
    n_b = len(backends)
    masks = _build_backend_masks(psr, backends)
    white_fn = _make_white_noise_fn(psr.toaerrs ** 2, masks)
    ecorr_phi_fn = _make_ecorr_phi_fn(dat['ecorr_pmasks'])

    F_rn_j = jnp.array(dat['F_rn'])
    U_j = jnp.array(dat['U_ecorr'])
    F_j = jnp.hstack([F_rn_j, U_j])
    f_j = jnp.array(dat['f_rn'])
    df_j = jnp.array(dat['df_rn'])
    y_j = jnp.array(dat['residuals'])
    N = len(psr.toas)

    i_wn = 2            # start of EFAC/EQUAD block
    i_ec = 2 + 2 * n_b  # start of ECORR block

    def logl(theta):
        wvar = white_fn(theta[i_wn:i_ec])
        Nm1 = 1.0 / wvar
        ldN = jnp.sum(jnp.log(wvar))
        ytNy = jnp.sum(y_j ** 2 * Nm1)
        Nm1F = F_j * Nm1[:, None]
        FtNF = Nm1F.T @ F_j
        FtNy = Nm1F.T @ y_j

        phi_rn = ds.powerlaw(f_j, df_j, theta[0], theta[1])
        phi_ec = ecorr_phi_fn(theta[i_ec:])
        phi_spec = jnp.concatenate([phi_rn, phi_ec])

        Sigma = jnp.diag(1.0 / phi_spec) + FtNF
        cfS = jnp.linalg.cholesky(Sigma)
        v = jax.scipy.linalg.cho_solve((cfS, True), FtNy)
        return -0.5 * (
            N * jnp.log(2 * jnp.pi) + ldN
            + jnp.sum(jnp.log(phi_spec))
            + 2 * jnp.sum(jnp.log(jnp.diag(cfS)))
            + ytNy - FtNy @ v
        )

    lo = ([BOUNDS_A[0], BOUNDS_G[0]]
          + [BOUNDS_EFAC[0]] * n_b + [BOUNDS_LOG10_EQUAD[0]] * n_b
          + [BOUNDS_LOG10_ECORR[0]] * n_b)
    hi = ([BOUNDS_A[1], BOUNDS_G[1]]
          + [BOUNDS_EFAC[1]] * n_b + [BOUNDS_LOG10_EQUAD[1]] * n_b
          + [BOUNDS_LOG10_ECORR[1]] * n_b)
    wn_start = _wn_ecorr_starts(n_b)
    starts = [
        [-17, 4] + wn_start,
        [-12, 4] + wn_start,
        [-15, 2] + wn_start,
        [-15, 6] + wn_start,
    ]
    names = ['rn_log10_A', 'rn_gamma']
    names += [f'{b}_efac' for b in backends]
    names += [f'{b}_log10_equad' for b in backends]
    names += [f'{b}_log10_ecorr' for b in backends]
    return logl, lo, hi, starts, names


# ---------------------------------------------------------------------------
# Model: RN + DM + WN + ECORR (4 + 3B params)
# ---------------------------------------------------------------------------

def model_rn_dm_wn_ecorr(psr, dat):
    """RN + DM + per-backend EFAC/EQUAD/ECORR."""
    backends = _get_backends(psr)
    n_b = len(backends)
    masks = _build_backend_masks(psr, backends)
    white_fn = _make_white_noise_fn(psr.toaerrs ** 2, masks)
    ecorr_phi_fn = _make_ecorr_phi_fn(dat['ecorr_pmasks'])

    F_rn_j = jnp.array(dat['F_rn'])
    F_dm_j = jnp.array(dat['F_dm'])
    U_j = jnp.array(dat['U_ecorr'])
    F_j = jnp.hstack([F_rn_j, F_dm_j, U_j])
    f_rn_j = jnp.array(dat['f_rn'])
    df_rn_j = jnp.array(dat['df_rn'])
    f_dm_j = jnp.array(dat['f_dm'])
    df_dm_j = jnp.array(dat['df_dm'])
    y_j = jnp.array(dat['residuals'])
    N = len(psr.toas)

    i_wn = 4            # start of EFAC/EQUAD block
    i_ec = 4 + 2 * n_b  # start of ECORR block

    def logl(theta):
        wvar = white_fn(theta[i_wn:i_ec])
        Nm1 = 1.0 / wvar
        ldN = jnp.sum(jnp.log(wvar))
        ytNy = jnp.sum(y_j ** 2 * Nm1)
        Nm1F = F_j * Nm1[:, None]
        FtNF = Nm1F.T @ F_j
        FtNy = Nm1F.T @ y_j

        phi_rn = ds.powerlaw(f_rn_j, df_rn_j, theta[0], theta[1])
        phi_dm = ds.powerlaw(f_dm_j, df_dm_j, theta[2], theta[3])
        phi_ec = ecorr_phi_fn(theta[i_ec:])
        phi_spec = jnp.concatenate([phi_rn, phi_dm, phi_ec])

        Sigma = jnp.diag(1.0 / phi_spec) + FtNF
        cfS = jnp.linalg.cholesky(Sigma)
        v = jax.scipy.linalg.cho_solve((cfS, True), FtNy)
        return -0.5 * (
            N * jnp.log(2 * jnp.pi) + ldN
            + jnp.sum(jnp.log(phi_spec))
            + 2 * jnp.sum(jnp.log(jnp.diag(cfS)))
            + ytNy - FtNy @ v
        )

    wn_start = _wn_ecorr_starts(n_b)
    lo = ([BOUNDS_A[0], BOUNDS_G[0], BOUNDS_A[0], BOUNDS_G[0]]
          + [BOUNDS_EFAC[0]] * n_b + [BOUNDS_LOG10_EQUAD[0]] * n_b
          + [BOUNDS_LOG10_ECORR[0]] * n_b)
    hi = ([BOUNDS_A[1], BOUNDS_G[1], BOUNDS_A[1], BOUNDS_G[1]]
          + [BOUNDS_EFAC[1]] * n_b + [BOUNDS_LOG10_EQUAD[1]] * n_b
          + [BOUNDS_LOG10_ECORR[1]] * n_b)
    starts = [
        [-17, 4, -17, 3] + wn_start,
        [-17, 4, -12, 3] + wn_start,
        [-12, 4, -17, 3] + wn_start,
        [-12, 4, -12, 3] + wn_start,
    ]
    names = ['rn_log10_A', 'rn_gamma', 'dm_log10_A', 'dm_gamma']
    names += [f'{b}_efac' for b in backends]
    names += [f'{b}_log10_equad' for b in backends]
    names += [f'{b}_log10_ecorr' for b in backends]
    return logl, lo, hi, starts, names


# ---------------------------------------------------------------------------
# Model: RN + chrom + WN + ECORR (5 + 3B params)
# ---------------------------------------------------------------------------

def model_rn_chrom_wn_ecorr(psr, dat):
    """RN + chromatic(α) + per-backend EFAC/EQUAD/ECORR."""
    backends = _get_backends(psr)
    n_b = len(backends)
    masks = _build_backend_masks(psr, backends)
    white_fn = _make_white_noise_fn(psr.toaerrs ** 2, masks)
    ecorr_phi_fn = _make_ecorr_phi_fn(dat['ecorr_pmasks'])

    F_rn_j = jnp.array(dat['F_rn'])
    F_ch_base_j = jnp.array(dat['F_ch_base'])
    fnorm_j = jnp.array(dat['fnorm'])
    U_j = jnp.array(dat['U_ecorr'])
    f_rn_j = jnp.array(dat['f_rn'])
    df_rn_j = jnp.array(dat['df_rn'])
    f_ch_j = jnp.array(dat['f_ch'])
    df_ch_j = jnp.array(dat['df_ch'])
    y_j = jnp.array(dat['residuals'])
    N = len(psr.toas)
    K_rn = F_rn_j.shape[1]
    K_ecorr = U_j.shape[1]

    i_wn = 5            # start of EFAC/EQUAD block
    i_ec = 5 + 2 * n_b  # start of ECORR block

    def logl(theta):
        wvar = white_fn(theta[i_wn:i_ec])
        Nm1 = 1.0 / wvar
        ldN = jnp.sum(jnp.log(wvar))
        ytNy = jnp.sum(y_j ** 2 * Nm1)

        # RN block
        Nm1F_rn = F_rn_j * Nm1[:, None]
        FtNy_rn = Nm1F_rn.T @ y_j

        # Chrom block (α-dependent)
        F_ch = F_ch_base_j * fnorm_j[:, None] ** theta[4]
        Nm1F_ch = F_ch * Nm1[:, None]
        FtNy_ch = Nm1F_ch.T @ y_j

        # ECORR block
        Nm1U = U_j * Nm1[:, None]
        FtNy_ec = Nm1U.T @ y_j

        # Assemble full F^T N^{-1} F
        K_ch = F_ch.shape[1]
        K_full = K_rn + K_ch + K_ecorr
        FtNF = jnp.zeros((K_full, K_full))
        # RN-RN
        FtNF = FtNF.at[:K_rn, :K_rn].set(Nm1F_rn.T @ F_rn_j)
        # RN-ch
        FtNF_rn_ch = Nm1F_rn.T @ F_ch
        FtNF = FtNF.at[:K_rn, K_rn:K_rn+K_ch].set(FtNF_rn_ch)
        FtNF = FtNF.at[K_rn:K_rn+K_ch, :K_rn].set(FtNF_rn_ch.T)
        # ch-ch
        FtNF = FtNF.at[K_rn:K_rn+K_ch, K_rn:K_rn+K_ch].set(Nm1F_ch.T @ F_ch)
        # RN-ec
        FtNF_rn_ec = Nm1F_rn.T @ U_j
        FtNF = FtNF.at[:K_rn, K_rn+K_ch:].set(FtNF_rn_ec)
        FtNF = FtNF.at[K_rn+K_ch:, :K_rn].set(FtNF_rn_ec.T)
        # ch-ec
        FtNF_ch_ec = Nm1F_ch.T @ U_j
        FtNF = FtNF.at[K_rn:K_rn+K_ch, K_rn+K_ch:].set(FtNF_ch_ec)
        FtNF = FtNF.at[K_rn+K_ch:, K_rn:K_rn+K_ch].set(FtNF_ch_ec.T)
        # ec-ec
        FtNF = FtNF.at[K_rn+K_ch:, K_rn+K_ch:].set(Nm1U.T @ U_j)

        FtNy_full = jnp.concatenate([FtNy_rn, FtNy_ch, FtNy_ec])

        phi_rn = ds.powerlaw(f_rn_j, df_rn_j, theta[0], theta[1])
        phi_ch = ds.powerlaw(f_ch_j, df_ch_j, theta[2], theta[3])
        phi_ec = ecorr_phi_fn(theta[i_ec:])
        phi_spec = jnp.concatenate([phi_rn, phi_ch, phi_ec])

        Sigma = jnp.diag(1.0 / phi_spec) + FtNF
        cfS = jnp.linalg.cholesky(Sigma)
        v = jax.scipy.linalg.cho_solve((cfS, True), FtNy_full)
        return -0.5 * (
            N * jnp.log(2 * jnp.pi) + ldN
            + jnp.sum(jnp.log(phi_spec))
            + 2 * jnp.sum(jnp.log(jnp.diag(cfS)))
            + ytNy - FtNy_full @ v
        )

    wn_start = _wn_ecorr_starts(n_b)
    lo = ([BOUNDS_A[0], BOUNDS_G[0], BOUNDS_A[0], BOUNDS_G[0], BOUNDS_ALPHA[0]]
          + [BOUNDS_EFAC[0]] * n_b + [BOUNDS_LOG10_EQUAD[0]] * n_b
          + [BOUNDS_LOG10_ECORR[0]] * n_b)
    hi = ([BOUNDS_A[1], BOUNDS_G[1], BOUNDS_A[1], BOUNDS_G[1], BOUNDS_ALPHA[1]]
          + [BOUNDS_EFAC[1]] * n_b + [BOUNDS_LOG10_EQUAD[1]] * n_b
          + [BOUNDS_LOG10_ECORR[1]] * n_b)
    starts = [
        [-17, 4, -17, 3, 4.0] + wn_start,
        [-17, 4, -12, 3, 4.0] + wn_start,
        [-12, 4, -17, 3, 4.0] + wn_start,
        [-12, 4, -12, 3, 4.0] + wn_start,
        [-17, 4, -17, 3, 8.0] + wn_start,
        [-17, 4, -12, 3, 8.0] + wn_start,
        [-12, 4, -17, 3, 8.0] + wn_start,
        [-12, 4, -12, 3, 8.0] + wn_start,
    ]
    names = ['rn_log10_A', 'rn_gamma', 'ch_log10_A', 'ch_gamma', 'ch_alpha']
    names += [f'{b}_efac' for b in backends]
    names += [f'{b}_log10_equad' for b in backends]
    names += [f'{b}_log10_ecorr' for b in backends]
    return logl, lo, hi, starts, names
