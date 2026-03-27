"""Multi-pulsar models: common uncorrelated red noise (CURN) and HD-correlated GWB."""

import numpy as np
import jax
import jax.numpy as jnp
import jax.scipy
import discovery as ds
from discovery.signals import fourierbasis

from .models import (
    BOUNDS_A, BOUNDS_G, BOUNDS_EFAC, BOUNDS_LOG10_EQUAD, BOUNDS_LOG10_ECORR,
    _get_backends, _build_backend_masks, _make_white_noise_fn,
    _make_ecorr_phi_fn, _wn_ecorr_starts, prepare_data,
)


# ---------------------------------------------------------------------------
# Data preparation for multi-pulsar analysis
# ---------------------------------------------------------------------------

def prepare_multi(psrs, components_rn=30, components_crn=30, ecorr=True,
                  fref=1400.0):
    """Prepare data for multiple pulsars with common noise basis.

    Builds per-pulsar Fourier bases at individual Tspan for intrinsic RN,
    plus common Fourier bases at global Tspan for CRN / GW signals.
    The different frequency grids naturally break the per-pulsar RN vs
    common RN degeneracy in the two-level Woodbury formulation.

    Returns list of data dicts, each augmented with F_crn, f_crn, df_crn.
    """
    T_global = ds.getspan(psrs)

    dats = []
    for psr in psrs:
        dat = prepare_data(psr, components_rn=components_rn, ecorr=ecorr,
                           fref=fref)

        # Common Fourier basis at global frequencies
        f_crn, df_crn, F_crn = fourierbasis(psr, components_crn, T=T_global)
        dat['f_crn'] = f_crn
        dat['df_crn'] = df_crn
        dat['F_crn'] = F_crn
        dat['K_crn'] = components_crn
        dat['T_global'] = T_global

        # Also build a per-pulsar RN basis at global frequencies
        # (same K as common, so phi_rn and phi_crn can be summed element-wise)
        f_rn_g, df_rn_g, F_rn_g = fourierbasis(psr, components_rn, T=T_global)
        dat['f_rn_global'] = f_rn_g
        dat['df_rn_global'] = df_rn_g
        dat['F_rn_global'] = F_rn_g

        dats.append(dat)

    return dats


# ---------------------------------------------------------------------------
# CURN: common uncorrelated red noise
# ---------------------------------------------------------------------------

def model_curn(psrs, dats, per_pulsar_mles=None):
    """CURN + per-pulsar RN + EFAC/EQUAD/ECORR.

    Uses two-level Woodbury with SEPARATE bases:
      Level 1: per-pulsar intrinsic RN (per-pulsar Tspan) + ECORR
      Level 2: common RN (global Tspan), uncorrelated (Gamma = I)

    Because per-pulsar and global Tspans differ, the Fourier bases have
    different frequency grids.  This naturally breaks the A-gamma degeneracy
    that plagues the summed-prior single-basis formulation, because the
    per-pulsar RN and CRN model power at genuinely different frequencies.

    Parameters
    ----------
    psrs : list of discovery.Pulsar
    dats : list of data dicts from prepare_multi()
    per_pulsar_mles : list of arrays or None
        If provided, MLE theta vectors from single-pulsar fits
        (e.g. from model_rn_wn_ecorr).  Layout must match
        [rn_A, rn_gamma, efac..., equad..., ecorr...].
        Only the WN+ECORR values (elements [2:]) are used for starting
        points; per-pulsar RN always starts weak so CRN absorbs the
        common signal.

    Returns
    -------
    logl, lo, hi, starts, names
        Same interface as single-pulsar model functions.

    Parameter vector layout:
        theta = [crn_A, crn_gamma,
                 rn_A_1, rn_gamma_1, efac_1, equad_1, ecorr_1,
                 rn_A_2, rn_gamma_2, efac_2, equad_2, ecorr_2,
                 ...]
    """
    N_psr = len(psrs)

    # Pre-build per-pulsar JIT-friendly data
    psr_info = []
    for psr, dat in zip(psrs, dats):
        backends = _get_backends(psr)
        n_b = len(backends)
        masks = _build_backend_masks(psr, backends)
        white_fn = _make_white_noise_fn(psr.toaerrs ** 2, masks)
        ecorr_phi_fn = _make_ecorr_phi_fn(dat['ecorr_pmasks'])

        # Level 1: intrinsic basis [F_rn (per-pulsar Tspan) | U_ecorr]
        F_int_j = jnp.hstack([jnp.array(dat['F_rn']),
                               jnp.array(dat['U_ecorr'])])
        # Level 2: CRN basis F_crn (global Tspan)
        F_crn_j = jnp.array(dat['F_crn'])

        psr_info.append({
            'F_int_j': F_int_j,
            'F_crn_j': F_crn_j,
            'f_rn_j': jnp.array(dat['f_rn']),
            'df_rn_j': jnp.array(dat['df_rn']),
            'f_crn_j': jnp.array(dat['f_crn']),
            'df_crn_j': jnp.array(dat['df_crn']),
            'y_j': jnp.array(dat['residuals']),
            'N_toa': len(psr.toas),
            'K_rn': dat['F_rn'].shape[1],
            'K_ec': dat['U_ecorr'].shape[1],
            'n_b': n_b,
            'white_fn': white_fn,
            'ecorr_phi_fn': ecorr_phi_fn,
            'backends': backends,
        })

    # Per-pulsar parameter count: 2 (RN) + 3*n_b (EFAC/EQUAD/ECORR)
    n_psr_params = [2 + 3 * pi['n_b'] for pi in psr_info]
    offsets = [2]  # first pulsar starts at index 2 (after CRN A, gamma)
    for n in n_psr_params[:-1]:
        offsets.append(offsets[-1] + n)

    def logl(theta):
        crn_A, crn_gamma = theta[0], theta[1]

        total = 0.0
        for i, pi in enumerate(psr_info):
            off = offsets[i]
            pp = theta[off:off + n_psr_params[i]]
            n_b = pi['n_b']

            # White noise
            i_ec = 2 + 2 * n_b
            wvar = pi['white_fn'](pp[2:i_ec])
            Nm1 = 1.0 / wvar
            ldN = jnp.sum(jnp.log(wvar))

            # --- Level 1: intrinsic RN + ECORR ---
            phi_rn = ds.powerlaw(pi['f_rn_j'], pi['df_rn_j'], pp[0], pp[1])
            phi_ec = pi['ecorr_phi_fn'](pp[i_ec:])
            phi_int = jnp.concatenate([phi_rn, phi_ec])

            y = pi['y_j']
            N_toa = pi['N_toa']
            F_int = pi['F_int_j']
            F_crn = pi['F_crn_j']

            Nm1F_int = F_int * Nm1[:, None]
            FtNF_int = Nm1F_int.T @ F_int
            FtNy_int = Nm1F_int.T @ y
            ytNy = jnp.sum(y ** 2 * Nm1)

            Sigma_int = jnp.diag(1.0 / phi_int) + FtNF_int
            cf_int = jnp.linalg.cholesky(Sigma_int)
            v_int = jax.scipy.linalg.cho_solve((cf_int, True), FtNy_int)

            # --- Level 2: CRN (per-pulsar independent for Gamma = I) ---
            phi_crn = ds.powerlaw(pi['f_crn_j'], pi['df_crn_j'],
                                  crn_A, crn_gamma)

            # F_crn^T C_i^{-1} terms via Woodbury identity on C_i
            Nm1F_crn = F_crn * Nm1[:, None]
            FcNy = Nm1F_crn.T @ y
            FcNFc = Nm1F_crn.T @ F_crn
            FcNF_int = Nm1F_crn.T @ F_int
            w_int = jax.scipy.linalg.cho_solve((cf_int, True), FcNF_int.T)

            FcCy = FcNy - FcNF_int @ v_int
            FcCFc = FcNFc - FcNF_int @ w_int

            Sigma_crn = jnp.diag(1.0 / phi_crn) + FcCFc
            cf_crn = jnp.linalg.cholesky(Sigma_crn)
            v_crn = jax.scipy.linalg.cho_solve((cf_crn, True), FcCy)

            # Full marginal log-likelihood contribution
            total += -0.5 * (
                N_toa * jnp.log(2 * jnp.pi) + ldN
                + jnp.sum(jnp.log(phi_int))
                + 2 * jnp.sum(jnp.log(jnp.diag(cf_int)))
                + jnp.sum(jnp.log(phi_crn))
                + 2 * jnp.sum(jnp.log(jnp.diag(cf_crn)))
                + ytNy - FtNy_int @ v_int - FcCy @ v_crn
            )

        return total

    # Bounds and names
    lo = [BOUNDS_A[0], BOUNDS_G[0]]
    hi = [BOUNDS_A[1], BOUNDS_G[1]]
    names = ['crn_log10_A', 'crn_gamma']

    for psr, pi in zip(psrs, psr_info):
        n_b = pi['n_b']
        lo += [BOUNDS_A[0], BOUNDS_G[0]]
        lo += [BOUNDS_EFAC[0]] * n_b + [BOUNDS_LOG10_EQUAD[0]] * n_b
        lo += [BOUNDS_LOG10_ECORR[0]] * n_b
        hi += [BOUNDS_A[1], BOUNDS_G[1]]
        hi += [BOUNDS_EFAC[1]] * n_b + [BOUNDS_LOG10_EQUAD[1]] * n_b
        hi += [BOUNDS_LOG10_ECORR[1]] * n_b

        names.append(f'{psr.name}_rn_log10_A')
        names.append(f'{psr.name}_rn_gamma')
        names += [f'{psr.name}_{b}_efac' for b in pi['backends']]
        names += [f'{psr.name}_{b}_log10_equad' for b in pi['backends']]
        names += [f'{psr.name}_{b}_log10_ecorr' for b in pi['backends']]

    # Multi-start: weak per-pulsar RN so CRN absorbs common power.
    # WN+ECORR from single-pulsar MLEs if available.
    psr_weak = []
    for k, pi in enumerate(psr_info):
        if per_pulsar_mles is not None:
            wn_ec = list(per_pulsar_mles[k][2:])
        else:
            wn_ec = _wn_ecorr_starts(pi['n_b'])
        psr_weak += [-18, 4] + wn_ec

    starts = []
    for crn_A in [-17, -14, -12]:
        for crn_g in [3, 5]:
            starts.append([crn_A, crn_g] + psr_weak)

    return logl, lo, hi, starts, names


# ---------------------------------------------------------------------------
# Hellings-Downs overlap reduction function
# ---------------------------------------------------------------------------

def hd_orf(pos_i, pos_j):
    """Hellings-Downs overlap reduction function.

    pos_i, pos_j : unit vectors (3,) for pulsar sky positions.
    Returns Gamma_ij.
    """
    cos_theta = jnp.dot(pos_i, pos_j)
    x = (1.0 - cos_theta) / 2.0
    # HD formula; handle autocorrelation (x=0) separately
    return jnp.where(x < 1e-10, 0.5,
                     1.5 * x * jnp.log(x) - 0.25 * x + 0.5)


def _build_hd_matrix(positions):
    """Build (N_psr, N_psr) Hellings-Downs ORF matrix.

    positions : list of (3,) arrays, unit vectors for pulsar sky positions.
    Returns JAX array of shape (N_psr, N_psr).
    """
    N = len(positions)
    Gamma = np.zeros((N, N))
    for i in range(N):
        Gamma[i, i] = 0.5
        for j in range(i + 1, N):
            g = float(hd_orf(jnp.array(positions[i]),
                             jnp.array(positions[j])))
            Gamma[i, j] = g
            Gamma[j, i] = g
    return jnp.array(Gamma)


# ---------------------------------------------------------------------------
# HD-correlated GWB model (two-level Woodbury)
# ---------------------------------------------------------------------------

def model_hd(psrs, dats, per_pulsar_mles=None):
    """HD-correlated GWB + per-pulsar RN + EFAC/EQUAD/ECORR.

    Uses two-level Woodbury:
    1. Per-pulsar: marginalise intrinsic RN + ECORR -> effective noise C_i
    2. Global: marginalise GW Fourier coefficients with HD-correlated prior

    Parameters
    ----------
    psrs : list of discovery.Pulsar
    dats : list of data dicts from prepare_multi()
    per_pulsar_mles : list of arrays or None
        If provided, MLE theta vectors from single-pulsar fits.
        See model_curn docstring for details.

    Returns
    -------
    logl, lo, hi, starts, names

    Parameter vector layout (same as model_curn):
        theta = [gw_A, gw_gamma,
                 rn_A_1, rn_gamma_1, efac_1, equad_1, ecorr_1,
                 ...]
    """
    N_psr = len(psrs)
    K_gw = dats[0]['K_crn']  # use the common basis for GW signal
    K2 = 2 * K_gw            # sin + cos

    # Hellings-Downs ORF matrix
    positions = [psr.pos for psr in psrs]
    Gamma = _build_hd_matrix(positions)

    # Pre-build per-pulsar data
    psr_info = []
    for psr, dat in zip(psrs, dats):
        backends = _get_backends(psr)
        n_b = len(backends)
        masks = _build_backend_masks(psr, backends)
        white_fn = _make_white_noise_fn(psr.toaerrs ** 2, masks)
        ecorr_phi_fn = _make_ecorr_phi_fn(dat['ecorr_pmasks'])

        # Intrinsic basis: [F_rn | U_ecorr]
        F_int_j = jnp.hstack([jnp.array(dat['F_rn']),
                               jnp.array(dat['U_ecorr'])])
        # GW basis (common frequencies)
        F_gw_j = jnp.array(dat['F_crn'])

        psr_info.append({
            'F_int_j': F_int_j,
            'F_gw_j': F_gw_j,
            'f_rn_j': jnp.array(dat['f_rn']),
            'df_rn_j': jnp.array(dat['df_rn']),
            'f_gw_j': jnp.array(dat['f_crn']),
            'df_gw_j': jnp.array(dat['df_crn']),
            'y_j': jnp.array(dat['residuals']),
            'N_toa': len(psr.toas),
            'K_rn': dat['F_rn'].shape[1],
            'K_ec': dat['U_ecorr'].shape[1],
            'n_b': n_b,
            'white_fn': white_fn,
            'ecorr_phi_fn': ecorr_phi_fn,
            'backends': backends,
        })

    n_psr_params = [2 + 3 * pi['n_b'] for pi in psr_info]
    offsets = [2]
    for n in n_psr_params[:-1]:
        offsets.append(offsets[-1] + n)

    def logl(theta):
        gw_A, gw_gamma = theta[0], theta[1]

        # GW prior spectrum (same for all pulsars, applied per frequency)
        phi_gw_f = ds.powerlaw(psr_info[0]['f_gw_j'],
                               psr_info[0]['df_gw_j'], gw_A, gw_gamma)

        # Build full GW prior: Phi_GW = Gamma kron diag(phi_gw)
        # Shape: (N_psr*K2, N_psr*K2)
        Phi_diag = jnp.diag(phi_gw_f)  # (K2, K2)
        Phi_GW = jnp.kron(Gamma, Phi_diag)

        # Per-pulsar: marginalise intrinsic noise, collect GW terms
        p0_total = 0.0  # accumulate per-pulsar log-normalisation
        FgCy_blocks = []
        FgCFg_blocks = []

        for i, pi in enumerate(psr_info):
            off = offsets[i]
            pp = theta[off:off + n_psr_params[i]]
            n_b = pi['n_b']

            # White noise
            i_ec = 2 + 2 * n_b
            wvar = pi['white_fn'](pp[2:i_ec])
            Nm1 = 1.0 / wvar
            ldN = jnp.sum(jnp.log(wvar))

            # Intrinsic prior: [phi_rn | phi_ecorr]
            phi_rn = ds.powerlaw(pi['f_rn_j'], pi['df_rn_j'], pp[0], pp[1])
            phi_ec = pi['ecorr_phi_fn'](pp[i_ec:])
            phi_int = jnp.concatenate([phi_rn, phi_ec])

            y = pi['y_j']
            N_toa = pi['N_toa']
            F_int = pi['F_int_j']
            F_gw = pi['F_gw_j']

            # --- Intrinsic Woodbury ---
            # Sigma_int = Phi_int^{-1} + F_int^T N^{-1} F_int
            Nm1F_int = F_int * Nm1[:, None]
            FtNF_int = Nm1F_int.T @ F_int
            FtNy_int = Nm1F_int.T @ y
            ytNy = jnp.sum(y ** 2 * Nm1)

            Sigma_int = jnp.diag(1.0 / phi_int) + FtNF_int
            cf_int = jnp.linalg.cholesky(Sigma_int)
            v_int = jax.scipy.linalg.cho_solve((cf_int, True), FtNy_int)

            # Per-pulsar log-normalisation (intrinsic part):
            # -0.5 [N_i log(2pi) + log|N_i| + log|Phi_int| + log|Sigma_int|
            #       + y^T N^{-1} y - (F_int^T N^{-1} y)^T Sigma_int^{-1} (F_int^T N^{-1} y)]
            p0_i = -0.5 * (
                N_toa * jnp.log(2 * jnp.pi) + ldN
                + jnp.sum(jnp.log(phi_int))
                + 2 * jnp.sum(jnp.log(jnp.diag(cf_int)))
                + ytNy - FtNy_int @ v_int
            )
            p0_total += p0_i

            # --- GW terms: F_gw^T C_i^{-1} y and F_gw^T C_i^{-1} F_gw ---
            # C_i^{-1} = N^{-1} - N^{-1} F_int Sigma_int^{-1} F_int^T N^{-1}
            Nm1F_gw = F_gw * Nm1[:, None]
            FgNy = Nm1F_gw.T @ y
            FgNF_int = Nm1F_gw.T @ F_int
            w_int = jax.scipy.linalg.cho_solve((cf_int, True), FgNF_int.T)

            FgCy = FgNy - FgNF_int @ v_int
            FgCFg = Nm1F_gw.T @ F_gw - FgNF_int @ w_int

            FgCy_blocks.append(FgCy)
            FgCFg_blocks.append(FgCFg)

        # --- Global GW Woodbury ---
        # Sigma_GW = Phi_GW^{-1} + block_diag(FgCFg_i)
        FgCy_full = jnp.concatenate(FgCy_blocks)
        FgCFg_full = jax.scipy.linalg.block_diag(*FgCFg_blocks)

        # Phi_GW^{-1} via Cholesky
        cf_Phi = jnp.linalg.cholesky(Phi_GW)
        ldPhi = 2 * jnp.sum(jnp.log(jnp.diag(cf_Phi)))
        Phi_inv = jax.scipy.linalg.cho_solve((cf_Phi, True),
                                              jnp.eye(N_psr * K2))

        Sigma_GW = Phi_inv + FgCFg_full
        cf_GW = jnp.linalg.cholesky(Sigma_GW)
        v_GW = jax.scipy.linalg.cho_solve((cf_GW, True), FgCy_full)

        logL_GW = -0.5 * (
            ldPhi
            + 2 * jnp.sum(jnp.log(jnp.diag(cf_GW)))
            - FgCy_full @ v_GW
        )

        return p0_total + logL_GW

    # Bounds and names (same layout as CURN)
    lo = [BOUNDS_A[0], BOUNDS_G[0]]
    hi = [BOUNDS_A[1], BOUNDS_G[1]]
    names = ['gw_log10_A', 'gw_gamma']

    for psr, pi in zip(psrs, psr_info):
        n_b = pi['n_b']
        lo += [BOUNDS_A[0], BOUNDS_G[0]]
        lo += [BOUNDS_EFAC[0]] * n_b + [BOUNDS_LOG10_EQUAD[0]] * n_b
        lo += [BOUNDS_LOG10_ECORR[0]] * n_b
        hi += [BOUNDS_A[1], BOUNDS_G[1]]
        hi += [BOUNDS_EFAC[1]] * n_b + [BOUNDS_LOG10_EQUAD[1]] * n_b
        hi += [BOUNDS_LOG10_ECORR[1]] * n_b

        names.append(f'{psr.name}_rn_log10_A')
        names.append(f'{psr.name}_rn_gamma')
        names += [f'{psr.name}_{b}_efac' for b in pi['backends']]
        names += [f'{psr.name}_{b}_log10_equad' for b in pi['backends']]
        names += [f'{psr.name}_{b}_log10_ecorr' for b in pi['backends']]

    if per_pulsar_mles is not None:
        psr_default = []
        for k, mle in enumerate(per_pulsar_mles):
            wn_ec = list(mle[2:])
            psr_default += [-18, 4] + wn_ec
    else:
        psr_default = []
        for pi in psr_info:
            psr_default += [-18, 4] + _wn_ecorr_starts(pi['n_b'])

    starts = []
    for gw_A in [-17, -14, -12]:
        for gw_g in [3, 5]:
            starts.append([gw_A, gw_g] + psr_default)

    return logl, lo, hi, starts, names
