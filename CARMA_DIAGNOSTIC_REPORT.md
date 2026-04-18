# CARMA Diagnostic Report

**Generated:** 2026-04-18  
**Branch:** `carma-diagnostic`  
**Script:** `run_carma_diagnostic.py` → `diag_results.json`  
**Plots:** `diagnostic_plots/`

---

## Section 1 — Environment

| Item | Value |
|------|-------|
| Python | 3.12.11 |
| JAX | 0.9.2 |
| tinygp | 0.3.1 |
| discovery | 0.5 |
| Device | cuda:0 |
| x64 enabled | True |
| `CARMA.from_quads` signature | `(alpha_quads: JAXArray, beta_quads: JAXArray, beta_mult: JAXArray) -> CARMA` |

Note: `quasisep.CARMA` direct constructor takes `(alpha: Any, beta: Any)` (not quads).

---

## Section 2 — Reproduce MK3/MK4 Injection

| Item | Value |
|------|-------|
| Pulsar | B1855+09 |
| N (TOAs) | 226 |
| Tspan | 19.6 yr |
| Signal RMS | 1.736 μs |
| White noise RMS | 1.02 ns |
| Fourier logL at truth (A=−14.0, γ=4.33) | **4048.74** |
| Fourier MLE logL | **4049.17** |
| MLE log10_A | −14.034 |
| MLE γ | 4.293 |

**Consistency check:** Fourier MLE logL = 4049.17, MK3 quoted ≈4049. Difference = 0.2 nats. ✓ Passes.

---

## Section 3 — Forward Evaluation of MK4 CARMA Constructions

All J ∈ {1..6} built successfully and returned finite init logL. No NaN at initialization.

| J | k(0,0) | init logL | NaN? | PSD ratio at k=1 | PSD ratio at k=5 |
|---|--------|-----------|------|-----------------|-----------------|
| 1 | 9.41e-12 | 3100.7 | No | 0.707 | 7.87 |
| 2 | 9.41e-12 | 3100.7 | No | 0.707 | 7.87 |
| 3 | 4.71e-12 | 3176.5 | No | 0.353 | 3.97 |
| 4 | 3.16e-12 | 3218.0 | No | 0.236 | 2.74 |
| 5 | 2.41e-12 | 3244.5 | No | 0.177 | 2.15 |
| 6 | 1.98e-12 | 3262.9 | No | 0.142 | 1.83 |

**Observation:** Init PSD systematically over-powers the high-frequency end and under-powers the low-frequency end (PSD ratio > 1 at k≥3 for J=1; ratio significantly > 1 at k=5 for all J). The init is poorly calibrated. Plots: `diagnostic_plots/init_psd_J{1..6}.png`.

---

## Section 4 — Optimisation Trajectory

L-BFGS-B run for J ∈ {1..6}, 500 max iterations. Fourier MLE reference: **4049.17**.

| J | n_params | init logL | final logL | ΔlogL vs Fourier | nit | converged | Wall time (s) | k(0,0) final | NaN in ±0.1 nbr |
|---|----------|-----------|------------|-----------------|-----|-----------|--------------|--------------|-----------------|
| 1 | 4 | 3100.7 | 3543.92 | −505.25 | 11 | ✓ | <0.1 | 1.40e-08 | 0/50 |
| 2 | 8 | 3100.7 | 3543.81 | −505.36 | 11 | ✓ | <0.1 | 1.76e-08 | 0/50 |
| 3 | 12 | 3176.5 | 3547.43 | −501.74 | 12 | ✓ | <0.1 | 1.32e-08 | 0/50 |
| 4 | 16 | 3218.0 | 3535.52 | −513.65 | 16 | ✓ | 0.1 | 2.36e-09 | 0/50 |
| 5 | 20 | 3244.5 | 3662.23 | −386.94 | 46 | ✓ | 0.2 | 3.73e-12 | 0/50 |
| 6 | 24 | 3262.9 | 3739.17 | −310.00 | 75 | ✓ | 0.3 | 4.46e-12 | 0/50 |

**Observations:**

1. **Large logL deficit:** All J values achieve logL far below the Fourier MLE (gaps of 310–514 nats). This is a catastrophic failure to match the Fourier likelihood.

2. **J=1 and J=2 converge to the same solution** (logL=3543.9/3543.8, nit=11) despite different parameterizations — strong sign of identifiability issues or optimization getting stuck in the same local minimum.

3. **logL improves monotonically with J** (J=5: −387, J=6: −310 vs Fourier), consistent with more components providing more expressive power, but convergence remains far from Fourier.

4. **Very few iterations:** J=1,2,3 converge in 11–12 iterations — suspiciously fast, indicating early convergence to a local minimum or degenerate landscape.

5. **k(0,0) instability at J≥5:** Drops from ~1e-8 (J=1..4) to ~4e-12 (J=5,6) — a 3000× decrease, suggesting the optimizer has collapsed variance into degenerate components.

6. **No NaN in ±0.1 neighbourhood for any J** — the landscape is smooth around the final solutions.

Plots: `diagnostic_plots/traj_J{J}.png`, `diagnostic_plots/final_psd_J{J}.png`.

---

## Section 5 — Post-hoc (log10_A, γ) Extraction

Polyfit of log10(PSD) vs log10(f) over band [0.8/T, 35/T]. Injected truth: log10_A=−14.0, γ=4.33.

| J | slope | intercept | γ (unweighted) | γ (weighted, ∝1/f) | log10_A | rms(log_psd − fit) |
|---|-------|-----------|----------------|--------------------|---------|--------------------|
| 1 | −4.045 | ... | 4.045 | 4.196 | −13.889 | 0.541 |
| 2 | −4.047 | ... | 4.047 | 4.196 | −13.889 | 0.541 |
| 3 | −3.906 | ... | 3.906 | 3.464 | −13.908 | 0.574 |
| 4 | −3.184 | ... | 3.184 | 3.403 | −13.968 | 0.532 |
| 5 | −3.333 | ... | 3.333 | 1.103 | −13.916 | 0.423 |
| 6 | −0.066 | ... | 0.066 | −2.217 | −13.964 | 1.002 |

**Observations:**

1. **γ extraction is unreliable.** Values range from 0.07 (J=6) to 4.05 (J=1,2), with the injected truth being 4.33. Even the closest (J=1,2) are biased by 0.3.

2. **J=6 PSD is essentially flat** (γ≈0.07) — the optimizer has produced a CARMA PSD that looks nothing like a power law. The rms of log-PSD residuals (1.00) confirms severe deviation from a power-law shape.

3. **Weighted vs unweighted diverge at high J** — at J=5,6 the two estimates differ by >2 units of γ, indicating the PSD shape is not power-law-like.

4. **log10_A is relatively stable** (~−13.9 to −14.0), near the injected value, for all J. The amplitude extraction is more robust than the spectral index.

Plots: `diagnostic_plots/psd_residuals_J{J}.png`.

---

## Section 6 — Single True CARMA(p,q) Sanity Test ⚠️ MOST IMPORTANT

Testing native `quasisep.CARMA` (NOT a sum) with hand-picked physical parameters.  
Parameters: τ_real=5yr, f_osc=1/(5yr), Q=2, σ≈1μs, normalized by Tspan=19.6yr.

| Model | Build? | k(0,0) | logL | logL finite? | value_and_grad finite? | 20-step L-BFGS final logL |
|-------|--------|--------|------|-------------|----------------------|--------------------------|
| CARMA(1,0) | ✓ | 1.27e-13 | 3343.62 | ✓ | **✗** | **−∞** |
| CARMA(2,1) | ✓ | 4.06e-14 | −4980.27 | ✓ | ✓ | 3500.0 |
| CARMA(2,0) | ✓ | **NaN** | **−∞** | **✗** | **✗** | **FAIL (cuSolver error)** |
| CARMA(4,2) | ✓ | **NaN** | **−∞** | **✗** | **✗** | **FAIL (cuSolver error)** |

**Detailed findings:**

### CARMA(1,0) — OU kernel
- Builds successfully; logL=3343.62 (finite and positive).
- **`value_and_grad` returns non-finite gradient.** Optimization produces −∞.
- The OU kernel at τ=5yr is too far in parameter space; gradient computation fails.

### CARMA(2,1) — damped oscillator
- Builds, logL at init = −4980.27 (negative — init is poor, prior too narrow).
- **`value_and_grad` is finite.** 20-step L-BFGS recovers to logL=3500.0 — substantial improvement.
- This is the only model that supports gradient-based optimization successfully.

### CARMA(2,0) — underdamped (no MA term)
- `k(0,0) = NaN` immediately on build.
- logL = −∞. `value_and_grad` returns non-finite values.
- **Fails with a cuSolver internal error** during eigendecomposition on GPU.
- CARMA(p,0) with no MA terms appears to be unsupported or numerically singular in `from_quads`.

### CARMA(4,2) — product of two quadratics
- Same failure as CARMA(2,0): `k(0,0) = NaN`, logL = −∞.
- **cuSolver internal error** (GPU eigendecomposition).
- Higher-order CARMA via `from_quads` with the given parameterization is broken.

**Root cause hypothesis:** `quasisep.CARMA.from_quads` internally performs an eigendecomposition to construct the state-space representation. For certain parameter configurations (particularly when the MA polynomial has no roots, i.e., CARMA(p,0)), or for higher-order systems, the GPU cuSolver fails with an internal error. CARMA(2,1) with a single MA coefficient avoids this code path and works.

---

## Section 7 — Summary Table

### MK4-style CARMA-sum models (Section 4 results)

| Model | params | init_logL | final_logL | ΔlogL vs Fourier | poles/timescales | extracted γ | convergence | NaN in ±0.1 nbr |
|-------|--------|-----------|------------|-----------------|-----------------|-------------|-------------|-----------------|
| CARMA-sum J=1 | 4 | 3100.7 | 3543.9 | −505.3 | 1 complex pair | 4.045 | ✓ (11 iters) | 0/50 |
| CARMA-sum J=2 | 8 | 3100.7 | 3543.8 | −505.4 | 2 complex pairs | 4.047 | ✓ (11 iters) | 0/50 |
| CARMA-sum J=3 | 12 | 3176.5 | 3547.4 | −501.7 | 3 complex pairs | 3.906 | ✓ (12 iters) | 0/50 |
| CARMA-sum J=4 | 16 | 3218.0 | 3535.5 | −513.7 | 4 complex pairs | 3.184 | ✓ (16 iters) | 0/50 |
| CARMA-sum J=5 | 20 | 3244.5 | 3662.2 | −386.9 | 5 complex pairs | 3.333 | ✓ (46 iters) | 0/50 |
| CARMA-sum J=6 | 24 | 3262.9 | 3739.2 | −310.0 | 6 complex pairs | 0.066 | ✓ (75 iters) | 0/50 |

### Native CARMA models (Section 6 results)

| Model | params | init_logL | final_logL | ΔlogL vs Fourier | poles/timescales | extracted γ | convergence | NaN in ±0.1 nbr |
|-------|--------|-----------|------------|-----------------|-----------------|-------------|-------------|-----------------|
| CARMA(1,0) | 3 | 3343.6 | −∞ | n/a | τ=5yr (real) | — | ✗ (vg non-finite) | n/a |
| CARMA(2,1) | 3 | −4980.3 | ~3500 | ~−549 | f_osc=1/(5yr), Q=2 | — | ✓ (partial) | n/a |
| CARMA(2,0) | 3 | −∞ | −∞ | n/a | f_osc=1/(5yr), Q=2 | — | ✗ (cuSolver) | n/a |
| CARMA(4,2) | 3 | −∞ | −∞ | n/a | 2 complex pairs | — | ✗ (cuSolver) | n/a |

### Plain-English Diagnostic Summary

**What looks healthy:**

- The injection reproduces MK3/MK4 exactly (logL=4049.17, diff < 1 nat). The data pipeline is correct.
- All CARMA-sum constructions (J=1..6) build without error and produce finite logL at initialization. The `make_carma_sum_kernel` function works.
- L-BFGS-B converges without NaN (0/50 neighbourhood checks all finite) for all CARMA-sum models.
- CARMA(2,1) via native `quasisep.CARMA` builds successfully and gradient-based optimization makes progress (logL rises from −4980 to +3500 in 20 steps).

**What looks broken:**

1. **All CARMA-sum models are far from the Fourier MLE** (gaps of 310–514 nats). The optimization converges but to a solution that is a much worse fit than a simple 2-parameter Fourier power law. This suggests the CARMA-sum parameterization cannot adequately approximate a power-law spectrum, or the optimizer is stuck in poor local minima.

2. **J=1 and J=2 converge to the same logL** despite J=2 having twice the parameters — a clear identifiability failure.

3. **γ extraction from the CARMA PSD is unreliable** (true γ=4.33; extracted values range from 0.07 to 4.05). At J≥5 the extracted γ becomes meaningless (near-flat PSD). The post-hoc polyfit approach does not produce stable spectral parameters.

4. **Native CARMA(2,0) and CARMA(4,2) are broken** — they produce k(0,0)=NaN immediately and trigger a cuSolver GPU internal error during eigendecomposition. These model orders cannot be used.

5. **CARMA(1,0) (OU) gradient computation fails** — logL is finite but `value_and_grad` returns non-finite gradients, making optimization impossible from this starting point.

6. **k(0,0) collapses at J≥5** from ~1e-8 to ~4e-12, indicating the optimizer has pushed variance to degenerate values to exploit numerical effects rather than fitting the true spectral shape.
