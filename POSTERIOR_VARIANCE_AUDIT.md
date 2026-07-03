# Posterior Variance Audit — CARMA(3,2) Time-Domain Validation Notebook

**Date:** 2026-04-19  
**Auditor:** automated (claude-sonnet-4.6)  
**Scope:** `carma32_time_domain_validation.ipynb` — all three sections

---

## 1. Code Locations and Variance Paths

| Section | Notebook Cell | Variance path | Status |
|---------|--------------|---------------|--------|
| 1 (seed ensemble whitening) | Cell 7 | `tinygp.GaussianProcess.condition(y, t_pred).gp.variance` | ⚠️ **PATHOLOGICAL** |
| 2 (spectral index sweep) | Cell 15 | same tinygp path | ⚠️ **PATHOLOGICAL** |
| 3 — total signal band | Cell 22 | explicit Woodbury `diag(K) - sum(V²,axis=0)` | ✅ correct |
| 3 — RN / DM sub-panels | Cell 23 | mean only, no 1σ band plotted | N/A |
| 3 — PSD credible band | Cell 25 | `sample_laplace` in logit-space + sigmoid transform | ✅ correct |

### Cell 7 / 15 exact code (tinygp path)

```python
gp_obj = tinygp.GaussianProcess(kern, toas, diag=wvar)
cond   = gp_obj.condition(y, t_pred).gp
mean   = cond.loc                     # posterior mean
sigma  = jnp.sqrt(cond.variance)      # posterior std  ← THIS IS WRONG
```

### Cell 22 exact code (Woodbury path)

```python
# Kps shape (N_pred, N_train), L = cholesky(K_tot + N)
Vp     = jnp.linalg.solve(L, Kps.T)          # (N, N_pred)
var    = Kpp_diag - jnp.sum(Vp**2, axis=0)   # correct posterior variance
sigma  = jnp.sqrt(var)
```

---

## 2. Numerical Sanity Check — Section 1, Seed 42 (γ = 4.33, log₁₀A = −14)

All numbers at the Laplace MAP estimate (`theta_mean` from `_tdv_cache/seed42_A-14.00_g4.33.pkl`).

| Quantity | Value |
|----------|-------|
| Prior std `√k(0,0)` | **2.930 µs** |
| Woodbury posterior std — mean over 300-pt prediction grid | **0.470 µs** |
| Woodbury posterior std — max over grid | **0.878 µs** |
| Woodbury max / prior std | **0.30×** (physically correct: posterior ≤ prior) |
| tinygp `cond.variance` std — mean over same grid | **122.07 µs** |
| tinygp `cond.variance` std — max over grid | **122.07 µs** |
| **tinygp / Woodbury ratio — mean** | **96 685×** |
| **tinygp / Woodbury ratio — max** | **447 456×** |
| tinygp max var / prior var | **1735×** |
| Any Woodbury var < 0? | No |

### Interpretation

The tinygp quasisep Kalman-smoother `variance` output is **~10⁵× larger than the correct Woodbury posterior variance** and **~1735× larger than the prior variance** — a physically impossible result (posterior uncertainty cannot exceed prior uncertainty). This is the MK4 failure mode documented in `gp_noise_analysis_MK4.ipynb` cell 22, now confirmed numerically for the CARMA(3,2) kernel.

The Woodbury result is well-behaved: posterior std is 0.47 µs on average vs a 2.93 µs prior, a sensible ~6× reduction given 226 data points with white-noise level ~0.8 µs.

---

## 3. Root Cause

`tinygp`'s quasisep (state-space) Kalman smoother computes the predictive variance via a forward-backward pass that accumulates floating-point cancellations. For a CARMA(3,2) kernel whose state-space representation has large off-diagonal covariance blocks — common at high dynamic range (log₁₀A ≈ −14, white noise ≈ 10⁻¹³ s²) — catastrophic cancellation in the smoother covariance update produces large positive spurious variance. The dense Woodbury formula avoids this by computing `K − K(K+N)⁻¹K` via a stable Cholesky solve, which never suffers the same cancellation.

**The posterior mean `cond.loc` is unaffected** — the Kalman filter mean update is numerically stable. Only the variance is wrong.

---

## 4. Impact on Results

### Sections 1 and 2 (whitening diagnostics)

The **whitening residuals and all scalar pass/fail statistics** (RMS ratio, Shapiro–Wilk p-value, Ljung–Box p-value) are computed from `whiten_carma32`, which uses the innovations filter directly and does **not** use `cond.variance`. They are numerically correct.

The **1σ shaded band in the time-series figures** (Cell 7 / Cell 15) is incorrect — it is ~122 µs wide (≈ 41× the prior std) instead of the correct ~0.5 µs. This affects only the visual presentation of the figures, not any quantitative conclusion in the report.

### Section 3

The total-signal 1σ band (Cell 22, Woodbury) is correct. The PSD credible band (Cell 25, logit-space sampling) is correct.

---

## 5. Recommended Fix

Replace the tinygp variance call in Cells 7 and 15 with an explicit Woodbury computation, mirroring Cell 22:

```python
# Build dense kernel matrices (N=226 is small enough)
K  = jax.vmap(lambda ti: jax.vmap(lambda tj: kern.evaluate(ti, tj))(toas))(toas)
Kp = jax.vmap(lambda ti: jax.vmap(lambda tj: kern.evaluate(ti, tj))(toas))(t_pred)
Kpp_diag = jax.vmap(lambda ti: kern.evaluate(ti, ti))(t_pred)
C  = K + jnp.diag(wvar)
L  = jnp.linalg.cholesky(C)
# posterior mean
alpha      = jnp.linalg.solve(C, y)
mean_pred  = Kp @ alpha
# posterior variance (Woodbury)
V          = jnp.linalg.solve(L, Kp.T)        # (N, N_pred)
var_pred   = Kpp_diag - jnp.sum(V**2, axis=0)
sigma_pred = jnp.sqrt(jnp.clip(var_pred, 0))
```

With N = 226 and 300 prediction points, this runs in < 1 s on CPU.

---

## 6. Summary

| Check | Result |
|-------|--------|
| tinygp `cond.variance` equals Woodbury (within 10%)? | ❌ **No — off by ~10⁵×** |
| Posterior var exceeds prior var (MK4 failure mode)? | ✅ **Yes — confirmed (1735×)** |
| Quantitative whitening statistics affected? | ❌ No — unaffected |
| Section 3 posterior band affected? | ❌ No — uses Woodbury correctly |
| Fix available? | ✅ Yes — replace tinygp variance with Woodbury in Cells 7 & 15 |
