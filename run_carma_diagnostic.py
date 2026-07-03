"""
CARMA Diagnostic Script — produces all results for CARMA_DIAGNOSTIC_REPORT.md
Run with: python run_carma_diagnostic.py
Saves plots to diagnostic_plots/, results to diag_results.json
"""
import os, sys, time, json, inspect, warnings
warnings.filterwarnings('ignore')

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ─── JAX setup ────────────────────────────────────────────────────────────────
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp

import tinygp
from tinygp import GaussianProcess as TinyGP
from tinygp.kernels import quasisep

from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve

sys.path.insert(0, '/home/mattm/soft/discovery/src')
import discovery as ds
from discovery.signals import fourierbasis

os.makedirs('diagnostic_plots', exist_ok=True)

results = {}

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — Environment
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("SECTION 1 — Environment")
print("="*70)

import platform
env = {
    'python': platform.python_version(),
    'jax': jax.__version__,
    'tinygp': tinygp.__version__,
    'discovery': getattr(ds, '__version__', 'unknown'),
    'devices': [str(d) for d in jax.devices()],
    'x64_enabled': jax.config.jax_enable_x64,
    'carma_from_quads_sig': str(inspect.signature(quasisep.CARMA.from_quads)),
}
for k, v in env.items():
    print(f"  {k}: {v}")
results['section1'] = env

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — Reproduce MK3/MK4 injection
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("SECTION 2 — Reproduce MK3/MK4 injection")
print("="*70)

feather_dir = "/home/mattm/projects/HSYMT/data_products/"
import glob
disco_psrs = [ds.Pulsar.read_feather(f) for f in sorted(glob.glob(feather_dir + "*.feather"))[:3]]
psr = disco_psrs[0]
print(f"Pulsar: {psr.name}, {len(psr.toas)} TOAs, span={( psr.toas.max()-psr.toas.min())/(365.25*86400):.1f} yr")

np.random.seed(42)
INJ_LOG10_A = -14.0
INJ_GAMMA   = 4.33
INJ_COMPONENTS = 30

sb_psr = psr
sb_psr.residuals = np.array(sb_psr.toas) * 0.0
sb_psr.toaerrs   = np.full_like(sb_psr.toas, 1e-9, dtype=np.float64)

sb_Tspan = ds.getspan([sb_psr])
sb_f_rep, sb_df_rep, sb_F = fourierbasis(sb_psr, INJ_COMPONENTS, sb_Tspan)
sb_phi = ds.powerlaw(sb_f_rep, sb_df_rep, INJ_LOG10_A, INJ_GAMMA)

sb_coeffs = np.random.randn(2 * INJ_COMPONENTS) * np.sqrt(sb_phi)
sb_signal = sb_F @ sb_coeffs
sb_white  = np.random.randn(len(sb_psr.toas)) * sb_psr.toaerrs
sb_resid  = sb_signal + sb_white

sb_sort    = np.argsort(sb_psr.toas)
sb_toas_s  = jnp.array(sb_psr.toas[sb_sort] - sb_psr.toas.min())
sb_resid_j = jnp.array(sb_resid[sb_sort])
sb_wvar_j  = jnp.array(sb_psr.toaerrs[sb_sort]**2)
N_data     = len(sb_toas_s)
fyr = 1.0 / (365.25 * 86400)

signal_rms = float(np.std(sb_signal))
white_rms  = float(np.std(sb_white))
print(f"N={N_data}, Tspan={sb_Tspan/(365.25*86400):.1f} yr")
print(f"Signal RMS: {signal_rms*1e6:.3f} μs, White RMS: {white_rms*1e9:.2f} ns")

# Fourier logL at truth
def fourier_logl(log10_A, gamma):
    phi = ds.powerlaw(sb_f_rep, sb_df_rep, log10_A, gamma)
    K   = sb_F @ np.diag(phi) @ sb_F.T
    C   = K + np.diag(sb_psr.toaerrs**2)
    cf  = cho_factor(C)
    log_det = 2.0 * np.sum(np.log(np.diag(cf[0])))
    alpha = cho_solve(cf, sb_resid)
    N = len(sb_resid)
    return -0.5 * N * np.log(2*np.pi) - 0.5 * log_det - 0.5 * sb_resid @ alpha

logl_at_truth = float(fourier_logl(INJ_LOG10_A, INJ_GAMMA))
print(f"Fourier logL at truth: {logl_at_truth:.2f}")

# Fourier MLE
res_fourier = minimize(lambda x: -fourier_logl(x[0], x[1]),
                       x0=[INJ_LOG10_A, INJ_GAMMA], method='Nelder-Mead',
                       options={'xatol': 1e-6, 'fatol': 1e-10, 'maxiter': 500})
ref_A, ref_g = res_fourier.x
fourier_mle_logl = float(-res_fourier.fun)
print(f"Fourier MLE logL: {fourier_mle_logl:.2f}, log10_A={ref_A:.4f}, γ={ref_g:.4f}")

# Check vs MK3/MK4 quoted ~4049
diff_from_mk3 = abs(fourier_mle_logl - 4049)
if diff_from_mk3 > 20:
    print(f"WARNING: logL={fourier_mle_logl:.2f} differs from MK3 quoted ~4049 by {diff_from_mk3:.1f} nats")
else:
    print(f"OK: logL={fourier_mle_logl:.2f} consistent with MK3 quoted ~4049 (diff={diff_from_mk3:.1f})")

results['section2'] = {
    'pulsar': psr.name,
    'N': N_data,
    'Tspan_yr': float(sb_Tspan/(365.25*86400)),
    'signal_rms_us': signal_rms*1e6,
    'white_rms_ns': white_rms*1e9,
    'logl_at_truth': logl_at_truth,
    'fourier_mle_logl': fourier_mle_logl,
    'mle_log10_A': float(ref_A),
    'mle_gamma': float(ref_g),
    'diff_from_mk3_4049': diff_from_mk3,
}

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — Forward evaluation of MK4 CARMA constructions
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("SECTION 3 — Forward evaluation of MK4 CARMA constructions")
print("="*70)

t_scale = float(sb_Tspan)
sb_toas_norm = sb_toas_s / t_scale

def make_carma_sum_kernel(params, J=4):
    params_2d = params.reshape(J, 4)
    c0_j    = jnp.exp(params_2d[:, 0])
    c1_j    = jnp.exp(params_2d[:, 1])
    d0_j    = jnp.exp(params_2d[:, 2])
    sigma_j = jnp.exp(params_2d[:, 3])
    kernel = quasisep.CARMA.from_quads(
        jnp.array([c0_j[0], c1_j[0]]),
        jnp.array([d0_j[0]]),
        jnp.array([sigma_j[0]]))
    for j in range(1, J):
        kernel = kernel + quasisep.CARMA.from_quads(
            jnp.array([c0_j[j], c1_j[j]]),
            jnp.array([d0_j[j]]),
            jnp.array([sigma_j[j]]))
    return kernel

def carma_sum_psd(f_hz, params, J=4, Tspan=None):
    omega_n = 2 * np.pi * f_hz * Tspan
    params_2d = np.array(params).reshape(J, 4)
    total = np.zeros_like(f_hz)
    for j in range(J):
        c0, c1, d0, sigma = np.exp(params_2d[j])
        alpha0, alpha1 = c0, c1
        beta0, beta1 = d0 * sigma, sigma
        A = (1j * omega_n)**2 + alpha1 * (1j * omega_n) + alpha0
        B = beta0 + beta1 * (1j * omega_n)
        total += np.abs(B)**2 / np.abs(A)**2
    return 2 * Tspan * total

def powerlaw_psd(f, log10_A, gamma):
    A = 10.0**log10_A
    return (A**2 / (12 * np.pi**2)) * fyr**(gamma - 3) * f**(-gamma)

def init_carma_params(J, Q_init=2.0):
    k_harmonics = np.logspace(np.log10(1.0), np.log10(30.0), J)
    omega_harmonics = 2 * np.pi * k_harmonics
    delta_lnk = np.log(30.0) / max(J - 1, 1)
    init_list = []
    for j in range(J):
        c0 = omega_harmonics[j]**2
        c1 = omega_harmonics[j] / Q_init
        f_j_hz = k_harmonics[j] / sb_Tspan
        S_phys = powerlaw_psd(f_j_hz, INJ_LOG10_A, INJ_GAMMA)
        df_norm = k_harmonics[j] * delta_lnk / sb_Tspan
        sigma = np.sqrt(np.abs(S_phys * df_norm))
        init_list.append([np.log(c0), np.log(c1), np.log(1.0), np.log(sigma)])
    return np.array(init_list).flatten()

# Fourier K=30 frequencies
f_k30 = np.array([(k+1)/sb_Tspan for k in range(30)])
psd_truth_k30 = powerlaw_psd(f_k30, INJ_LOG10_A, INJ_GAMMA)

sec3 = {}
for J in [1, 2, 3, 4, 5, 6]:
    print(f"\n  J={J}:")
    try:
        params0 = init_carma_params(J)
        kernel = make_carma_sum_kernel(jnp.array(params0), J=J)
        k00 = float(kernel.evaluate(0.0, 0.0))
        gp = TinyGP(kernel, sb_toas_norm, diag=sb_wvar_j)
        logl0 = float(gp.log_probability(sb_resid_j))
        has_nan = np.isnan(logl0) or np.isinf(logl0)
        print(f"    k(0,0)={k00:.4e}, init logL={logl0:.2f}, NaN={has_nan}")

        # PSD at K=30 frequencies
        psd_carma_k30 = carma_sum_psd(f_k30, params0, J=J, Tspan=sb_Tspan)
        ratio = psd_carma_k30 / psd_truth_k30
        print(f"    PSD ratio (CARMA/PL) at K=1..5: {ratio[:5]}")

        # Plot init PSD vs truth
        f_plot = np.logspace(np.log10(0.5/sb_Tspan), np.log10(50/sb_Tspan), 300)
        psd_c = carma_sum_psd(f_plot, params0, J=J, Tspan=sb_Tspan)
        psd_pl = powerlaw_psd(f_plot, INJ_LOG10_A, INJ_GAMMA)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.loglog(f_plot*1e9, psd_pl*1e12, 'k-', lw=2, label='Injected power law')
        ax.loglog(f_plot*1e9, np.abs(psd_c)*1e12, 'C3-', lw=2, label=f'J={J} CARMA init')
        ax.axvline(1e9/sb_Tspan, color='gray', ls=':', alpha=0.5, label='1/T')
        ax.axvline(30e9/sb_Tspan, color='gray', ls='--', alpha=0.5, label='30/T')
        ax.set_xlabel('Frequency (nHz)')
        ax.set_ylabel('PSD (μs²/nHz)')
        ax.set_title(f'J={J} CARMA init PSD vs injected power law')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, which='both')
        fig.tight_layout()
        fig.savefig(f'diagnostic_plots/init_psd_J{J}.png', dpi=150)
        plt.close(fig)
        print(f"    Saved init_psd_J{J}.png")

        sec3[J] = {
            'k00': k00, 'init_logl': logl0, 'nan': has_nan,
            'psd_ratio_k30': ratio.tolist(),
        }
    except Exception as e:
        print(f"    ERROR: {e}")
        sec3[J] = {'error': str(e)}

results['section3'] = sec3

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — Optimisation trajectory
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("SECTION 4 — Optimisation trajectory")
print("="*70)

cpu_device = jax.devices('cpu')[0]

def optimize_carma_diag(J, timeout=300):
    """Run L-BFGS-B with callback. Returns detailed result dict."""
    init_params = init_carma_params(J)
    trajectory = []  # (logL, grad_norm)

    vg = jax.jit(
        jax.value_and_grad(lambda x: -(
            TinyGP(make_carma_sum_kernel(x, J=J), sb_toas_norm, diag=sb_wvar_j)
            .log_probability(sb_resid_j)
        )),
        device=cpu_device)

    # JIT warmup
    try:
        v0, g0 = vg(jnp.array(init_params, dtype=jnp.float64))
    except Exception as e:
        return {'J': J, 'success': False, 'error': str(e)}

    trajectory.append({'logL': float(-v0), 'grad_norm': float(np.linalg.norm(np.array(g0)))})

    def obj(x):
        v, g = vg(jnp.array(x, dtype=jnp.float64))
        vf, gf = float(v), np.array(g, dtype=np.float64)
        trajectory.append({'logL': -vf, 'grad_norm': float(np.linalg.norm(gf))})
        return vf, gf

    t0 = time.perf_counter()
    res = minimize(obj, x0=init_params, method='L-BFGS-B', jac=True,
                   options={'maxiter': 500, 'ftol': 1e-13, 'gtol': 1e-7})
    t_opt = time.perf_counter() - t0

    final_logl = float(-res.fun)
    n_params = 4 * J
    bic = n_params * np.log(N_data) - 2 * final_logl
    aic = 2 * n_params - 2 * final_logl

    # Parse final params
    p2d = np.array(res.x).reshape(J, 4)
    components = []
    for j in range(J):
        lc0, lc1, ld0, ls = p2d[j]
        c0, c1, d0, sigma = np.exp(lc0), np.exp(lc1), np.exp(ld0), np.exp(ls)
        # Pole: roots of s^2 + c1*s + c0 = 0
        disc = c1**2 - 4*c0
        if disc >= 0:
            r1 = (-c1 + np.sqrt(disc)) / 2
            r2 = (-c1 - np.sqrt(disc)) / 2
            pole_type = 'real'
            omega0 = None
            Q_val = None
            tau1_yr = -1/r1 / (365.25*86400) / t_scale if r1 < 0 else None
            tau2_yr = -1/r2 / (365.25*86400) / t_scale if r2 < 0 else None
        else:
            omega0 = np.sqrt(c0 - c1**2/4)
            alpha = c1/2
            pole_type = 'complex'
            Q_val = np.sqrt(c0) / c1
            tau1_yr = 1/alpha / (365.25*86400) / t_scale if alpha > 0 else None
            tau2_yr = None
            omega0_hz = omega0 / (2*np.pi) / t_scale  # Hz in physical units
        components.append({
            'log_c0': lc0, 'log_c1': lc1, 'log_d0': ld0, 'log_sigma': ls,
            'c0': c0, 'c1': c1, 'd0': d0, 'sigma': sigma,
            'pole_type': pole_type,
            'Q': float(Q_val) if Q_val is not None else None,
            'tau_yr': float(tau1_yr) if tau1_yr is not None else None,
        })

    # k(0,0) at final params
    try:
        k_final = make_carma_sum_kernel(jnp.array(res.x), J=J)
        k00_final = float(k_final.evaluate(0.0, 0.0))
    except Exception as e:
        k00_final = float('nan')

    # NaN neighbourhood check: 50 random ±0.1 perturbations
    nan_count = 0
    finite_count = 0
    neginf_count = 0
    for _ in range(50):
        perturb = res.x + np.random.randn(len(res.x)) * 0.1
        try:
            v_p, _ = vg(jnp.array(perturb, dtype=jnp.float64))
            vf = float(v_p)
            if np.isnan(vf): nan_count += 1
            elif np.isinf(vf): neginf_count += 1
            else: finite_count += 1
        except:
            nan_count += 1

    # PSD ratio at K=30 frequencies
    try:
        psd_final = carma_sum_psd(f_k30, res.x, J=J, Tspan=sb_Tspan)
        psd_ratio_final = (psd_final / psd_truth_k30).tolist()
    except:
        psd_ratio_final = None

    # Plot trajectory
    logls = [t['logL'] for t in trajectory]
    gnorms = [t['grad_norm'] for t in trajectory]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(logls, 'C0-', lw=1.5)
    ax1.axhline(fourier_mle_logl, color='gray', ls='--', lw=1.5, label=f'Fourier MLE ({fourier_mle_logl:.1f})')
    ax1.set_xlabel('Iteration')
    ax1.set_ylabel('logL')
    ax1.set_title(f'J={J} optimization trajectory')
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)
    ax2.semilogy(gnorms, 'C1-', lw=1.5)
    ax2.set_xlabel('Iteration')
    ax2.set_ylabel('|∇| (grad norm)')
    ax2.set_title(f'J={J} gradient norm')
    ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(f'diagnostic_plots/traj_J{J}.png', dpi=150)
    plt.close(fig)

    # Plot final PSD
    f_plot = np.logspace(np.log10(0.5/sb_Tspan), np.log10(50/sb_Tspan), 300)
    psd_c_final = carma_sum_psd(f_plot, res.x, J=J, Tspan=sb_Tspan)
    psd_pl = powerlaw_psd(f_plot, INJ_LOG10_A, INJ_GAMMA)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.loglog(f_plot*1e9, psd_pl*1e12, 'k-', lw=2, label='Injected power law')
    ax.loglog(f_plot*1e9, np.abs(psd_c_final)*1e12, 'C3-', lw=2, label=f'J={J} CARMA final')
    ax.axvline(1e9/sb_Tspan, color='gray', ls=':', alpha=0.5)
    ax.axvline(30e9/sb_Tspan, color='gray', ls='--', alpha=0.5)
    ax.set_xlabel('Frequency (nHz)')
    ax.set_ylabel('PSD (μs²/nHz)')
    ax.set_title(f'J={J} CARMA final PSD (logL={final_logl:.1f}, Fourier={fourier_mle_logl:.1f})')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, which='both')
    fig.tight_layout()
    fig.savefig(f'diagnostic_plots/final_psd_J{J}.png', dpi=150)
    plt.close(fig)
    print(f"  J={J}: logL={final_logl:.2f}, nit={res.nit}, ok={res.success}, t={t_opt:.1f}s, "
          f"NaN_neighbours={nan_count}/50, k00={k00_final:.4e}")

    return {
        'J': J, 'logL': final_logl, 'bic': bic, 'aic': aic,
        'nit': res.nit, 'success': bool(res.success), 'time': t_opt,
        'k00_final': k00_final,
        'components': components,
        'trajectory_len': len(trajectory),
        'nan_neighbours': nan_count,
        'neginf_neighbours': neginf_count,
        'finite_neighbours': finite_count,
        'psd_ratio_final_k30': psd_ratio_final,
        'delta_logl_vs_fourier': final_logl - fourier_mle_logl,
    }

carma_results = {}
for J in [1, 2, 3, 4, 5, 6]:
    r = optimize_carma_diag(J)
    carma_results[J] = r

results['section4'] = {str(J): r for J, r in carma_results.items()}

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — Post-hoc (log10_A, γ) extraction
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("SECTION 5 — Post-hoc (log10_A, γ) extraction")
print("="*70)

sec5 = {}
f_psd_fine = np.logspace(np.log10(0.5/sb_Tspan), np.log10(50/sb_Tspan), 500)
f_band = (f_psd_fine >= 0.8/sb_Tspan) & (f_psd_fine <= 35/sb_Tspan)
log_f_fit = np.log10(f_psd_fine[f_band])
psd_pl_band = powerlaw_psd(f_psd_fine[f_band], INJ_LOG10_A, INJ_GAMMA)

for J in [1, 2, 3, 4, 5, 6]:
    r = carma_results[J]
    if 'error' in r or 'params' not in r:
        # params stored in components, reconstruct
        if 'components' not in r:
            sec5[J] = {'error': 'no params'}
            continue
        params = np.array([[c['log_c0'], c['log_c1'], c['log_d0'], c['log_sigma']]
                            for c in r['components']]).flatten()
    else:
        params = r['params']

    try:
        # Reconstruct params from components
        params = np.array([[c['log_c0'], c['log_c1'], c['log_d0'], c['log_sigma']]
                            for c in r['components']]).flatten()
        psd_c = carma_sum_psd(f_psd_fine, params, J=J, Tspan=sb_Tspan)
        log_psd_fit = np.log10(np.abs(psd_c[f_band]))

        # Unweighted polyfit
        coeffs = np.polyfit(log_f_fit, log_psd_fit, 1)
        gamma_extracted = -coeffs[0]
        log10_S_at_fyr = coeffs[1] + coeffs[0] * np.log10(fyr)
        log10_A_extracted = 0.5 * (log10_S_at_fyr + np.log10(12*np.pi**2) + 3*np.log10(fyr))
        polyfit_line = np.polyval(coeffs, log_f_fit)
        rms_residuals = float(np.sqrt(np.mean((log_psd_fit - polyfit_line)**2)))

        # Weighted polyfit (weights ∝ 1/f)
        weights = 1.0 / f_psd_fine[f_band]
        weights /= weights.sum()
        coeffs_w = np.polyfit(log_f_fit, log_psd_fit, 1, w=weights)
        gamma_w = -coeffs_w[0]

        print(f"  J={J}: γ_unweighted={gamma_extracted:.3f}, γ_weighted={gamma_w:.3f}, "
              f"log10_A={log10_A_extracted:.3f}, rms_logpsd={rms_residuals:.4f}")

        # Plot residuals
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(log_f_fit, log_psd_fit - polyfit_line, 'C3.', ms=4, alpha=0.7, label='residuals')
        ax.axhline(0, color='gray', ls='--', lw=1)
        ax.set_xlabel('log10(f / Hz)')
        ax.set_ylabel('log10(PSD) − polyfit')
        ax.set_title(f'J={J} PSD polyfit residuals (rms={rms_residuals:.4f})')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(f'diagnostic_plots/psd_residuals_J{J}.png', dpi=150)
        plt.close(fig)

        sec5[J] = {
            'slope': float(coeffs[0]), 'intercept': float(coeffs[1]),
            'gamma_unweighted': float(gamma_extracted),
            'gamma_weighted': float(gamma_w),
            'log10_A': float(log10_A_extracted),
            'rms_log_residuals': rms_residuals,
        }
    except Exception as e:
        print(f"  J={J}: ERROR {e}")
        sec5[J] = {'error': str(e)}

results['section5'] = {str(k): v for k, v in sec5.items()}

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — Single true CARMA(p,q) sanity test
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("SECTION 6 — Single true CARMA(p,q) sanity test  [MOST IMPORTANT]")
print("="*70)

# Physical parameters: τ_real=5yr, f_osc=1/(5yr), Q=2, σ for ~(1μs)² variance
yr2s = 365.25 * 86400
tau_real = 5.0 * yr2s   # 5 yr in seconds
f_osc    = 1.0 / (5.0 * yr2s)  # 1/(5yr) Hz
Q_osc    = 2.0
sigma_target = 1e-6  # 1 μs

# CARMA(1,0): OU kernel — s + 1/tau
# from_quads alpha=[], beta=[], sigma for OU: need CARMA(1,0)
# from_quads takes alpha (AR coeffs), beta (MA coeffs), sigma
# For CARMA(1,0): alpha=[1/tau], beta=[], sigma=sigma

# Actually quasisep.CARMA.from_quads takes quad factored form
# Let's check the signature
print(f"  CARMA.from_quads signature: {inspect.signature(quasisep.CARMA.from_quads)}")
# from tinygp source, from_quads(alpha, beta, sigma) where
# alpha = [a0, a1] for CARMA(2), beta = [b0] for MA(1)
# native CARMA(1,0): quasisep.CARMA(alpha=[1/tau], beta=[], sigma=sigma)

sec6 = {}

# Helper: try building and evaluating a native CARMA kernel
def test_native_carma(name, alpha_phys, beta_phys, sigma_phys, label):
    """
    alpha_phys: AR coefficients (physical, in 1/s units)
    beta_phys: MA coefficients
    sigma_phys: sigma in seconds
    label: human-readable
    """
    result = {'name': name, 'label': label}
    try:
        # Build using from_quads — but from_quads takes quadratic factors
        # alpha is [a0, a1] = coefficients of s^2 + a1*s + a0
        # For CARMA(1,0): use quasisep.CARMA directly if available
        # Check if quasisep.CARMA takes alpha, beta directly
        sig = inspect.signature(quasisep.CARMA)
        result['constructor_sig'] = str(sig)
        print(f"\n  {name}: constructor sig = {sig}")
    except Exception as e:
        result['constructor_sig'] = str(e)

    try:
        # Try from_quads with appropriate parameters
        alpha_arr = jnp.array(alpha_phys, dtype=jnp.float64)
        beta_arr  = jnp.array(beta_phys,  dtype=jnp.float64)
        sigma_arr = jnp.array([sigma_phys], dtype=jnp.float64)
        kernel = quasisep.CARMA.from_quads(alpha_arr, beta_arr, sigma_arr)
        result['build_success'] = True
    except Exception as e:
        result['build_success'] = False
        result['build_error'] = str(e)
        print(f"  {name}: build FAILED — {e}")
        return result

    try:
        k00 = float(kernel.evaluate(0.0, 0.0))
        result['k00'] = k00
        print(f"  {name}: k(0,0) = {k00:.4e}")
    except Exception as e:
        result['k00'] = float('nan')
        result['k00_error'] = str(e)

    try:
        gp = TinyGP(kernel, sb_toas_norm, diag=sb_wvar_j)
        logl = float(gp.log_probability(sb_resid_j))
        result['logl'] = logl
        result['logl_finite'] = np.isfinite(logl)
        print(f"  {name}: logL = {logl:.2f}, finite={np.isfinite(logl)}")
    except Exception as e:
        result['logl'] = float('nan')
        result['logl_error'] = str(e)
        print(f"  {name}: logL FAILED — {e}")

    try:
        # value_and_grad
        def neg_logl(p):
            k = quasisep.CARMA.from_quads(
                jnp.array(alpha_phys, dtype=jnp.float64) * jnp.exp(p[0]),
                jnp.array(beta_phys, dtype=jnp.float64) * jnp.exp(p[1]) if len(beta_phys) > 0 else jnp.array([], dtype=jnp.float64),
                jnp.array([sigma_phys], dtype=jnp.float64) * jnp.exp(p[2]))
            return -TinyGP(k, sb_toas_norm, diag=sb_wvar_j).log_probability(sb_resid_j)
        p0 = jnp.zeros(3, dtype=jnp.float64)
        vg_fn = jax.jit(jax.value_and_grad(neg_logl))
        v, g = vg_fn(p0)
        result['vg_finite'] = bool(np.isfinite(float(v)) and np.all(np.isfinite(np.array(g))))
        print(f"  {name}: value_and_grad finite={result['vg_finite']}")
    except Exception as e:
        result['vg_finite'] = False
        result['vg_error'] = str(e)
        print(f"  {name}: value_and_grad FAILED — {e}")

    # 20-step L-BFGS trajectory
    try:
        trajectory_logl = []
        def obj_lbfgs(x):
            v, g = jax.value_and_grad(neg_logl)(jnp.array(x, dtype=jnp.float64))
            vf, gf = float(v), np.array(g, dtype=np.float64)
            trajectory_logl.append(-vf)
            return vf, gf
        res_lbfgs = minimize(obj_lbfgs, x0=np.zeros(3), method='L-BFGS-B', jac=True,
                             options={'maxiter': 20})
        result['lbfgs_20_trajectory'] = trajectory_logl[:20]
        result['lbfgs_20_final_logl'] = float(-res_lbfgs.fun)
        print(f"  {name}: 20-step L-BFGS final logL = {-res_lbfgs.fun:.2f}")
    except Exception as e:
        result['lbfgs_error'] = str(e)
        print(f"  {name}: L-BFGS FAILED — {e}")

    return result

# CARMA(1,0): OU. alpha = [1/tau_real] (normalized), no MA coeffs
# In normalized time units (divided by Tspan):
tau_norm = tau_real / t_scale   # normalized time
alpha_ou = [1.0 / tau_norm]     # AR coeff for OU

# For CARMA(2,1): α=[ω0², 2α], β=[d0], σ
omega0_norm = 2*np.pi * f_osc * t_scale  # normalized angular freq
alpha_norm  = omega0_norm / (2*Q_osc)    # damping
alpha21 = [omega0_norm**2, 2*alpha_norm]
beta21  = [1.0]

# CARMA(2,0): underdamped, MA order 0 → beta=[]
alpha20 = [omega0_norm**2, 2*alpha_norm]
beta20  = []

# CARMA(4,2): product of two CARMA(2,1) quadratics
# First component: tau=5yr, Q=2
# Second component: tau=2yr, Q=3
tau2_norm = 2.0 * yr2s / t_scale
omega2_norm = 2*np.pi * (1.0/(2*yr2s)) * t_scale
alpha2_norm = omega2_norm / (2*3.0)
# CARMA(4,2) via from_quads: alpha = [a0_1, a1_1, a0_2, a1_2], beta = [b0_1, b0_2]
alpha42 = [omega0_norm**2, 2*alpha_norm, omega2_norm**2, 2*alpha2_norm]
beta42  = [1.0, 1.0]

sigma_norm = sigma_target  # rough sigma

test_cases = [
    ('CARMA(1,0)', alpha_ou,  [],      sigma_norm, 'OU, τ=5yr'),
    ('CARMA(2,1)', alpha21,   beta21,  sigma_norm, 'damped osc, f_osc=1/(5yr), Q=2'),
    ('CARMA(2,0)', alpha20,   beta20,  sigma_norm, 'underdamped osc (MA=0), f_osc=1/(5yr), Q=2'),
    ('CARMA(4,2)', alpha42,   beta42,  sigma_norm, 'product 2×CARMA(2,1)'),
]

for name, alpha_p, beta_p, sigma_p, label in test_cases:
    r = test_native_carma(name, alpha_p, beta_p, sigma_p, label)
    sec6[name] = r

results['section6'] = sec6

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — Summary table
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("SECTION 7 — Summary table")
print("="*70)

print(f"\n{'Model':<14} {'params':>6} {'init_logL':>10} {'final_logL':>11} {'ΔlogL_Fourier':>14} {'γ_extracted':>12} {'converged':>10} {'NaN_nbr':>8}")
print("-"*100)

for J in [1, 2, 3, 4, 5, 6]:
    r4 = carma_results.get(J, {})
    r5 = sec5.get(J, {})
    init_logl = sec3.get(J, {}).get('init_logl', float('nan'))
    final_logl = r4.get('logL', float('nan'))
    delta = r4.get('delta_logl_vs_fourier', float('nan'))
    gamma_ext = r5.get('gamma_unweighted', float('nan'))
    ok = r4.get('success', False)
    nan_n = r4.get('nan_neighbours', '?')
    print(f"CARMA-sum J={J}  {4*J:>6}  {init_logl:>10.1f}  {final_logl:>11.2f}  {delta:>+14.2f}  {gamma_ext:>12.3f}  {str(ok):>10}  {nan_n:>8}")

print()
for name, r6 in sec6.items():
    k00 = r6.get('k00', float('nan'))
    logl = r6.get('logl', float('nan'))
    vgf = r6.get('vg_finite', False)
    lbfgs_final = r6.get('lbfgs_20_final_logl', float('nan'))
    build_ok = r6.get('build_success', False)
    print(f"{name:<14} {'3':>6}  {'—':>10}  {logl:>11.2f}  {'—':>14}  {'—':>12}  build={build_ok}, vg={vgf}, 20stepL={lbfgs_final:.1f}")

# Save results
with open('diag_results.json', 'w') as f:
    json.dump(results, f, indent=2, default=str)
print("\nSaved diag_results.json")
print("\nDone. All sections complete.")
