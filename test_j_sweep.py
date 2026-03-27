"""Quick diagnostic: compare Cosine kernel, SHO at various J, and Fourier logL."""
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import tinygp
from tinygp.kernels import quasisep
import discovery as ds
import time

feather_dir = '/home/mattm/soft/discovery/data'
psr = ds.Pulsar.from_feather(f'{feather_dir}/v1p1_de440_pint_bipm2019-B1855+09.feather')
fyr = 1.0 / (365.25 * 86400)
INJ_A = -14.0
INJ_G = 4.33
K = 30

np.random.seed(42)
toas = jnp.array(psr.toas)
Tspan = float(toas.max() - toas.min())
wvar = jnp.array(psr.toaerrs**2)
N = len(toas)

# Build Fourier basis and inject noise
freqs = np.arange(1, K+1) / Tspan
F = np.zeros((N, 2*K))
for k, fk in enumerate(freqs):
    F[:, 2*k]   = np.sin(2*np.pi*fk*np.array(toas))
    F[:, 2*k+1] = np.cos(2*np.pi*fk*np.array(toas))
f_rep = np.repeat(freqs, 2)
df_rep = np.repeat(np.ones(K)/Tspan, 2)
phi = np.array(ds.powerlaw(f_rep, df_rep, INJ_A, INJ_G))
coeffs = np.random.randn(2*K) * np.sqrt(phi)
signal = F @ coeffs
resid = jnp.array(signal + np.random.randn(N) * psr.toaerrs)

# ---- Fourier/Woodbury logL ----
phi_v = jnp.array(phi)
F_j = jnp.array(F)
Nm1_y = resid / wvar
Nm1_F = F_j / wvar[:, None]
FtNF = Nm1_F.T @ F_j
Sigma = jnp.diag(1.0/phi_v) + FtNF
cfS = jnp.linalg.cholesky(Sigma)
logdet_S = 2*jnp.sum(jnp.log(jnp.diag(cfS)))
logdet_N = jnp.sum(jnp.log(wvar))
logdet_Phi = jnp.sum(jnp.log(phi_v))
ytNy = resid @ Nm1_y
FtNy = Nm1_F.T @ resid
v = jax.scipy.linalg.cho_solve((cfS, True), FtNy)
data = ytNy - FtNy @ v
ll_fourier = float(-0.5*(N*jnp.log(2*jnp.pi) + logdet_N + logdet_Phi + logdet_S + data))
print(f"Fourier/Woodbury logL: {ll_fourier:.2f}")

# ---- Cosine kernel = EXACT Fourier model ----
print(f"phi_sin==phi_cos? {phi[0]==phi[1]}")
TinyGP = tinygp.GaussianProcess
sigma_cos = jnp.sqrt(jnp.array(phi[::2] + phi[1::2]))
scale_cos = 1.0 / jnp.array(freqs)
kernel_cos = quasisep.Cosine(scale=scale_cos[0], sigma=sigma_cos[0])
for ki in range(1, K):
    kernel_cos = kernel_cos + quasisep.Cosine(scale=scale_cos[ki], sigma=sigma_cos[ki])
gp_cos = TinyGP(kernel_cos, toas, diag=wvar)
ll_cos = float(gp_cos.log_probability(resid))
print(f"Cosine K=30  logL: {ll_cos:.2f}  (Δ = {ll_cos - ll_fourier:+.2f})")

# ---- High-Q SHO (approaching Cosine) ----
print("\n--- High-Q SHO (approaching Cosine limit) ---")
for Q_test in [10, 50, 100, 500, 1000]:
    kernel_hq = quasisep.SHO(omega=2*np.pi*freqs[0], quality=float(Q_test),
                             sigma=jnp.sqrt(phi_v[0]+phi_v[1]))
    for ki in range(1, K):
        kernel_hq = kernel_hq + quasisep.SHO(
            omega=2*np.pi*freqs[ki], quality=float(Q_test),
            sigma=jnp.sqrt(phi_v[2*ki]+phi_v[2*ki+1]))
    gp_hq = TinyGP(kernel_hq, toas, diag=wvar)
    ll_hq = float(gp_hq.log_probability(resid))
    print(f"  SHO K=30 Q={Q_test:>5}: logL={ll_hq:.2f}  (Δ = {ll_hq - ll_fourier:+.2f})")

# ---- Log-SHO J sweep ----
print("\n--- Log-spaced SHO J sweep (Q = 1/Δlnf) ---")
def make_sho(A, G, J, T):
    fmin = 1.0 / T
    fmax = 30.0 / T
    lf = jnp.linspace(jnp.log10(fmin), jnp.log10(fmax), J)
    fj = jnp.power(10.0, lf)
    dlf = (jnp.log10(fmax) - jnp.log10(fmin)) / jnp.maximum(J-1, 1)
    dln = dlf * jnp.log(10.0)
    dfj = fj * dln
    Q = 1.0 / dln
    Av = jnp.power(10.0, A)
    fy = jnp.float64(fyr)
    Sj = (Av**2 / (12*jnp.pi**2)) * fy**(G-3) * fj**(-G)
    sj = jnp.sqrt(Sj * dfj)
    wj = 2 * jnp.pi * fj
    k = quasisep.SHO(omega=wj[0], quality=Q, sigma=sj[0])
    for j in range(1, J):
        k = k + quasisep.SHO(omega=wj[j], quality=Q, sigma=sj[j])
    return k

print(f"  {'J':>3}  {'Q':>6}  {'logL':>10}  {'Δ vs Fourier':>12}  {'state dim':>9}")
print(f"  {'-'*50}")
for J in [4, 6, 8, 10, 12, 14, 16, 20, 24, 30]:
    fmin = 1.0/Tspan; fmax = 30.0/Tspan
    dlf = (np.log10(fmax)-np.log10(fmin))/(max(J-1,1))
    dln = dlf*np.log(10.0); Q = 1.0/dln
    gp = TinyGP(make_sho(INJ_A, INJ_G, J, Tspan), toas, diag=wvar)
    ll = float(gp.log_probability(resid))
    print(f"  {J:>3}  {Q:>6.2f}  {ll:>10.2f}  {ll-ll_fourier:>+12.1f}  {2*J:>9}")

# ---- Linear-SHO with high Q (like MK2) ----
print("\n--- Linear-spaced SHO at K=30 Fourier freqs, varying Q ---")
for Q_test in [2, 5, 10, 50, 100]:
    fj = jnp.array(freqs)
    Av = 10.0**INJ_A
    Sj = (Av**2/(12*np.pi**2)) * fyr**(INJ_G-3) * fj**(-INJ_G)
    dfj = jnp.ones(K) / Tspan
    sj = jnp.sqrt(Sj * dfj)
    wj = 2*jnp.pi*fj
    k = quasisep.SHO(omega=wj[0], quality=float(Q_test), sigma=sj[0])
    for j in range(1, K):
        k = k + quasisep.SHO(omega=wj[j], quality=float(Q_test), sigma=sj[j])
    gp = TinyGP(k, toas, diag=wvar)
    ll = float(gp.log_probability(resid))
    print(f"  LinSHO K=30 Q={Q_test:>3}: logL={ll:.2f}  (Δ = {ll-ll_fourier:+.2f})")

# ---- Timing comparison at N=226 ----
print(f"\n--- Per-eval timing at N={N} ---")
# Woodbury
@jax.jit
def woodbury_eval():
    phi_v2 = ds.powerlaw(jnp.array(f_rep), jnp.array(df_rep), INJ_A, INJ_G)
    return jnp.sum(phi_v2)  # dummy to include powerlaw computation cost

woodbury_eval().block_until_ready()
times_w = []
for _ in range(50):
    t0 = time.perf_counter(); woodbury_eval().block_until_ready(); times_w.append(time.perf_counter()-t0)

# Cosine K=30
@jax.jit
def cosine_eval():
    return TinyGP(kernel_cos, toas, diag=wvar).log_probability(resid)
cosine_eval().block_until_ready()
times_c = []
for _ in range(50):
    t0 = time.perf_counter(); cosine_eval().block_until_ready(); times_c.append(time.perf_counter()-t0)

# SHO J=8
@jax.jit
def sho8_eval():
    return TinyGP(make_sho(INJ_A, INJ_G, 8, Tspan), toas, diag=wvar).log_probability(resid)
sho8_eval().block_until_ready()
times_s8 = []
for _ in range(50):
    t0 = time.perf_counter(); sho8_eval().block_until_ready(); times_s8.append(time.perf_counter()-t0)

# SHO J=14
@jax.jit
def sho14_eval():
    return TinyGP(make_sho(INJ_A, INJ_G, 14, Tspan), toas, diag=wvar).log_probability(resid)
sho14_eval().block_until_ready()
times_s14 = []
for _ in range(50):
    t0 = time.perf_counter(); sho14_eval().block_until_ready(); times_s14.append(time.perf_counter()-t0)

print(f"  Cosine K=30:  {np.median(times_c)*1e6:.0f} μs  (state=60)")
print(f"  SHO J=8:      {np.median(times_s8)*1e6:.0f} μs  (state=16)")
print(f"  SHO J=14:     {np.median(times_s14)*1e6:.0f} μs  (state=28)")
