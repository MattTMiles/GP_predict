"""
Diagnostic script for CARMA(3,2) Test A injection-recovery.

Covers:
  1. Seed ensemble (seeds 42-46) at log10_A=-14, gamma=4.33
  2. Gamma ensemble (seed=42) at gamma in {1.5, 2.0, 3.0, 4.33, 5.5}
  3. Q<0.5 failure investigation (Q=0.3, L-BFGS with Q=0.5 start)
  4. Time-domain RMS ratio at the TOAs (posterior mean vs injected GP)

Outputs: diagnostic_results.json (machine-readable) + printed tables.
"""

import os, sys
os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['TEMPO2'] = '/home/mattm/not_in_use_reference/tempo2/T2runtime'
sys.path.insert(0, '/home/mattm/soft/discovery/src')

import jax
jax.config.update('jax_enable_x64', True)

import json, time, warnings
import numpy as np
import jax.numpy as jnp
import tinygp
warnings.filterwarnings('ignore')

from enterprise_extensions.load_feathers import load_feathers_from_folder
from carma_pulsar.injection_enterprise import build_rn_pta, simulate_split, set_residuals
from carma_pulsar.single_pulsar_rn import logl_carma32_rn, bounds_lo, bounds_hi, make_starts
from carma_pulsar.carma32_physical import CARMA32Physical
from carma_pulsar.diagnostics import carma32_psd
from laplace_pulsar.core import laplace_fit
from laplace_pulsar.plotting import sample_laplace

YR = 365.25 * 86400.0
FEATHER_DIR = '/home/mattm/projects/HSYMT/data_products/'


def load_pulsar():
    psrs = load_feathers_from_folder(FEATHER_DIR)
    return [p for p in psrs if p.name == 'B1855+09'][0]


def run_one(psr, seed, log10_A=-14.0, gamma=4.33):
    """Run a single injection+recovery and return result dict."""
    toas_yr  = (psr.toas - psr.toas.min()) / YR
    Tspan_yr = (psr.toas.max() - psr.toas.min()) / YR
    wvar     = psr.toaerrs**2

    np.random.seed(seed)
    params = {
        'B1855+09_rednoise_log10_A': log10_A,
        'B1855+09_rednoise_gamma':   gamma,
    }
    pta, _ = build_rn_pta(psr)
    residuals, gpres = simulate_split(pta, params, sparse_cholesky=False)
    set_residuals(psr, residuals[0])
    y   = residuals[0]
    gp  = gpres[0]

    lo      = bounds_lo(Tspan_yr)
    hi      = bounds_hi(Tspan_yr)
    starts  = make_starts(Tspan_yr, wvar, residuals_s=y)
    logl    = logl_carma32_rn(toas_yr, y, wvar)
    result  = laplace_fit(logl, lo, hi, starts, n_keep=4)

    theta   = result['theta_mean']
    cov     = result['cov_theta']
    sig1    = np.sqrt(np.diag(cov))

    # Derived physical parameters
    tau_real = float(np.exp(theta[0]))
    omega_hz = float(np.exp(theta[1]))          # rad/yr
    Q_val    = float(np.exp(theta[2]))
    sigma_s  = float(np.exp(theta[5]))

    # GP posterior mean at the TOAs
    kernel  = CARMA32Physical(
        log_tau_real=float(theta[0]), log_omega=float(theta[1]),
        log_Q=float(theta[2]), beta1=float(theta[3]),
        beta2=float(theta[4]), log_sigma=float(theta[5]),
    )
    gp_obj  = tinygp.GaussianProcess(kernel, jnp.array(toas_yr), diag=jnp.array(wvar))
    _, cond = gp_obj.condition(jnp.array(y), jnp.array(toas_yr))
    post_mean = np.array(cond.loc)
    post_std  = np.array(jnp.sqrt(cond.variance))

    rms_resid   = float(np.std(post_mean - gp))
    rms_gp_inj  = float(np.std(gp))
    rms_wn      = float(np.sqrt(np.mean(wvar)))
    rms_ratio   = rms_resid / rms_gp_inj if rms_gp_inj > 0 else np.nan

    # Expected ratio if tracking perfectly ≈ rms_wn / rms_gp_inj
    expected_ratio = rms_wn / rms_gp_inj if rms_gp_inj > 0 else np.nan

    return {
        'seed': seed, 'log10_A': log10_A, 'gamma': gamma,
        'theta': theta.tolist(), 'sig1': sig1.tolist(),
        'tau_real_yr': tau_real,
        'omega_2pi_yr': omega_hz / (2*np.pi),
        'Q': Q_val,
        'sigma_us': sigma_s * 1e6,
        'logl_max': float(result['logl_max']),
        'wall_s': float(result['t_seconds']),
        'rms_gp_inj_us': rms_gp_inj * 1e6,
        'rms_wn_us': rms_wn * 1e6,
        'rms_resid_us': rms_resid * 1e6,
        'rms_ratio': float(rms_ratio),
        'expected_ratio': float(expected_ratio),
        'post_mean': post_mean.tolist(),
        'post_std': post_std.tolist(),
        'gp_inj': gp.tolist(),
        'y': y.tolist(),
        'toas_yr': toas_yr.tolist(),
    }


# ---------------------------------------------------------------------------
# Diagnostic 1: Seed ensemble
# ---------------------------------------------------------------------------

print("="*60)
print("DIAGNOSTIC 1: Seed ensemble (seeds 42-46, gamma=4.33)")
print("="*60)

psr = load_pulsar()
seed_results = []
for seed in [42, 43, 44, 45, 46]:
    t0 = time.time()
    r  = run_one(psr, seed=seed, log10_A=-14.0, gamma=4.33)
    seed_results.append(r)
    print(f"\n--- seed={seed} ---")
    print(f"  logl_max={r['logl_max']:.2f}  wall={r['wall_s']:.1f}s")
    print(f"  tau_real={r['tau_real_yr']:.3f}yr  omega/(2pi)={r['omega_2pi_yr']:.4f}yr⁻¹  Q={r['Q']:.3f}")
    print(f"  sigma={r['sigma_us']:.3f}µs  rms_gp_inj={r['rms_gp_inj_us']:.3f}µs")
    print(f"  rms(post_mean - gp_inj)={r['rms_resid_us']:.3f}µs  ratio={r['rms_ratio']:.4f}  (expected≈{r['expected_ratio']:.4f})")
    names = ['log_tau_real','log_omega','log_Q','beta1','beta2','log_sigma']
    for n,v,e in zip(names, r['theta'], r['sig1']):
        print(f"    {n:>14s} = {v:+.4f} ± {e:.4f}")

# ---------------------------------------------------------------------------
# Diagnostic 2: Gamma ensemble
# ---------------------------------------------------------------------------

print("\n" + "="*60)
print("DIAGNOSTIC 2: Gamma ensemble (seed=42, gamma in {1.5,2.0,3.0,4.33,5.5})")
print("="*60)

psr2 = load_pulsar()
gamma_results = []
for gamma in [1.5, 2.0, 3.0, 4.33, 5.5]:
    r = run_one(psr2, seed=42, log10_A=-14.0, gamma=gamma)
    gamma_results.append(r)
    print(f"\n--- gamma={gamma} ---")
    print(f"  logl_max={r['logl_max']:.2f}  wall={r['wall_s']:.1f}s")
    print(f"  tau_real={r['tau_real_yr']:.3f}yr  omega/(2pi)={r['omega_2pi_yr']:.4f}yr⁻¹  Q={r['Q']:.3f}")
    print(f"  rms_gp_inj={r['rms_gp_inj_us']:.3f}µs  rms(post_mean - gp)={r['rms_resid_us']:.3f}µs  ratio={r['rms_ratio']:.4f}  (expected≈{r['expected_ratio']:.4f})")

# ---------------------------------------------------------------------------
# Diagnostic 3: Q < 0.5 failure investigation
# ---------------------------------------------------------------------------

print("\n" + "="*60)
print("DIAGNOSTIC 3: Q < 0.5 failure investigation")
print("="*60)

psr3 = load_pulsar()
toas_yr3 = (psr3.toas - psr3.toas.min()) / YR
wvar3    = psr3.toaerrs**2
Tspan3   = float(toas_yr3.max() - toas_yr3.min())

# Use a synthetic signal drawn from Q=0.3 kernel itself
rng = np.random.default_rng(42)
y_synth = rng.standard_normal(len(toas_yr3)) * psr3.toaerrs

# Test 1: kernel construction at Q=0.3
print("\n[3a] Construct CARMA32Physical at Q=0.3 ...")
k_low_Q = CARMA32Physical(
    log_tau_real=np.log(2.0),   # tau=2yr
    log_omega=np.log(0.5),      # omega=0.5 rad/yr
    log_Q=np.log(0.3),          # Q=0.3 (overdamped)
    beta1=0.0, beta2=0.0,
    log_sigma=np.log(3e-6),     # sigma=3µs
)
k00 = float(k_low_Q.evaluate(jnp.array(0.0), jnp.array(0.0)))
print(f"  k(0,0) = {k00:.6e}   finite={np.isfinite(k00)}")

# Test 2: tinygp GP log_probability at Q=0.3
print("\n[3b] tinygp.GaussianProcess.log_probability at Q=0.3 ...")
try:
    gp_low = tinygp.GaussianProcess(k_low_Q, jnp.array(toas_yr3), diag=jnp.array(wvar3))
    lp_low = gp_low.log_probability(jnp.array(y_synth))
    print(f"  log_probability = {float(lp_low):.4f}   finite={np.isfinite(float(lp_low))}")
except Exception as e:
    print(f"  EXCEPTION: {e}")

# Test 3: JAX gradient at Q=0.3
print("\n[3c] jax.grad of logl at Q=0.3 starting point ...")
logl3 = logl_carma32_rn(toas_yr3, y_synth, wvar3)
theta_q03 = np.array([
    np.log(2.0),      # log_tau_real
    np.log(0.5),      # log_omega
    np.log(0.3),      # log_Q   <-- OVERDAMPED
    0.0, 0.0,
    np.log(3e-6),
])
try:
    lv = float(logl3(jnp.array(theta_q03)))
    print(f"  logl at Q=0.3 start: {lv:.4f}   finite={np.isfinite(lv)}")
    grad_fn = jax.grad(logl3)
    g = grad_fn(jnp.array(theta_q03))
    print(f"  gradient at Q=0.3:  {np.array(g)}")
    print(f"  gradient finite:    {np.all(np.isfinite(np.array(g)))}")
except Exception as e:
    print(f"  EXCEPTION: {e}")

# Test 4: L-BFGS-B with Q=0.5 start
print("\n[3d] L-BFGS-B optimisation starting from Q=0.5 ...")
from scipy.optimize import minimize

lo3 = bounds_lo(Tspan3)
hi3 = bounds_hi(Tspan3)

def phi_from_theta_np(theta, lo, hi):
    # logit transform: phi = log((theta-lo)/(hi-theta))
    x = (theta - lo) / (hi - lo)
    x = np.clip(x, 1e-10, 1-1e-10)
    return np.log(x / (1 - x))

def theta_from_phi_np(phi, lo, hi):
    x = 1.0 / (1.0 + np.exp(-phi))
    return lo + (hi - lo) * x

def neg_logl_phi(phi):
    theta = theta_from_phi_np(phi, lo3, hi3)
    val = float(logl3(jnp.array(theta)))
    return -val if np.isfinite(val) else 1e10

theta_q05 = np.array([
    np.log(2.0),
    np.log(0.5),
    np.log(0.5),   # Q=0.5 exactly
    0.0, 0.0,
    np.log(3e-6),
])
phi_q05 = phi_from_theta_np(theta_q05, lo3, hi3)
print(f"  Starting theta: {theta_q05}")
print(f"  logl at Q=0.5 start: {float(logl3(jnp.array(theta_q05))):.4f}")

try:
    opt = minimize(neg_logl_phi, phi_q05, method='L-BFGS-B',
                   options={'maxiter': 200, 'ftol': 1e-12})
    theta_opt = theta_from_phi_np(opt.x, lo3, hi3)
    print(f"  Optimisation success: {opt.success}  fun={opt.fun:.4f}  nit={opt.nit}")
    print(f"  Recovered Q = {np.exp(theta_opt[2]):.4f}")
    print(f"  Final theta: {theta_opt}")
    q05_test = {'success': bool(opt.success), 'final_Q': float(np.exp(theta_opt[2])), 'fun': float(opt.fun)}
except Exception as e:
    print(f"  EXCEPTION: {e}")
    q05_test = {'success': False, 'error': str(e)}

# Test 5: Scan logl along Q axis (Q from 0.1 to 20) to see landscape
print("\n[3e] Scanning log-likelihood along log_Q axis (all other params fixed at MAP) ...")
psr_maprun = load_pulsar()
np.random.seed(42)
params_map = {'B1855+09_rednoise_log10_A': -14.0, 'B1855+09_rednoise_gamma': 4.33}
pta_map, _ = build_rn_pta(psr_maprun)
res_map, gp_map = simulate_split(pta_map, params_map, sparse_cholesky=False)
set_residuals(psr_maprun, res_map[0])
y_map    = res_map[0]
toas_map = (psr_maprun.toas - psr_maprun.toas.min()) / YR
wvar_map = psr_maprun.toaerrs**2
logl_map = logl_carma32_rn(toas_map, y_map, wvar_map)

# MAP theta from seed=42
theta_map42 = np.array(seed_results[0]['theta'])  # seed=42 is first
Q_vals_scan = np.logspace(np.log10(0.1), np.log10(100), 40)
logl_scan = []
for Qv in Q_vals_scan:
    th_q = theta_map42.copy()
    th_q[2] = np.log(Qv)
    lv = float(logl_map(jnp.array(th_q)))
    logl_scan.append(lv)
    
print("  Q_val   logl")
for Qv, lv in zip(Q_vals_scan[::4], logl_scan[::4]):
    finite_flag = 'OK' if np.isfinite(lv) else 'NON-FINITE'
    print(f"  Q={Qv:6.2f}  logl={lv:10.3f}  {finite_flag}")

# ---------------------------------------------------------------------------
# Save all results
# ---------------------------------------------------------------------------

print("\n" + "="*60)
print("Saving results to diagnostic_results.json ...")

results_out = {
    'seed_ensemble': [{k: v for k, v in r.items() if k not in ('post_mean','post_std','gp_inj','y','toas_yr')} for r in seed_results],
    'gamma_ensemble': [{k: v for k, v in r.items() if k not in ('post_mean','post_std','gp_inj','y','toas_yr')} for r in gamma_results],
    'q_low_test': {
        'k00': k00, 'k00_finite': bool(np.isfinite(k00)),
        'Q05_lbfgs': q05_test,
        'Q_scan': [{'Q': float(q), 'logl': float(l)} for q,l in zip(Q_vals_scan, logl_scan)],
    },
}

with open('/home/mattm/projects/GP_predict/diagnostic_results.json', 'w') as f:
    json.dump(results_out, f, indent=2)

print("Done.")
