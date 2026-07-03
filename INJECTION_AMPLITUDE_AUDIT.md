# Injection Amplitude Audit — CARMA(3,2) Time-Domain Validation

**Date:** 2026-04-18  
**Scope:** Audit only. No fits re-run, no code changed.

---

## 1. The Formula as Written in the Notebook

Cell 10 of `carma32_time_domain_validation.ipynb` contains:

```python
def compute_log10A_for_target_rms(gamma, Tspan_yr, K=30, target_rms_s=1e-6):
    freqs_yr = np.arange(1, K + 1) / Tspan_yr        # yr^{-1}
    psd_unit = (1.0 / (12.0 * np.pi**2)) * freqs_yr**(-gamma)  # labelled "s² yr" at A=1
    variance_unit_A1 = 2.0 * np.sum(psd_unit / Tspan_yr)        # s²  at A=1
    A = target_rms_s / np.sqrt(variance_unit_A1)
    return np.log10(A)
```

**Unit assumptions stated in comments:** frequencies in yr⁻¹, PSD in s² yr, variance in s².

---

## 2. Verification at log₁₀A = −14, γ = 3, K = 30, Tspan = 19.6 yr

Using the enterprise `powerlaw` formula exactly as implemented in
`enterprise/signals/gp_priors.py`:

```python
phi_k = A**2 / (12 * pi**2) * fyr**(gamma-3) * f_Hz_k**(-gamma) * df_Hz
```

where `fyr = 1 / (365.25 × 86400 s) = 3.1688 × 10⁻⁸ Hz`,
`f_Hz_k = k / T_s`, `df_Hz = 1 / T_s`, `T_s = 19.6 × 365.25 × 86400 = 6.1853 × 10⁸ s`.

Summing over K = 30 modes (factor 2 for sin and cos):

| Quantity | Value |
|:---------|------:|
| `fyr^(gamma-3)` at γ = 3 | 1.000000 (exactly 1 for γ = 3) |
| `sigma²_total` | 7.762 × 10⁻¹³ s² |
| RMS | 8.810 × 10⁻⁷ s |
| **RMS in µs** | **0.881 µs** |

**Sanity check PASSES:** log₁₀A = −14, γ = 3 produces RMS ≈ 0.88 µs, solidly in the 0.1–10 µs
range expected for realistic PTA red noise.

---

## 3. Correct Inversion for 1 µs Target at γ = 3

Starting from the enterprise formula and converting to yr units:

```
phi_k  =  A² / (12π²)  ×  fyr^(γ-3)  ×  f_Hz_k^{-γ}  ×  df_Hz
       =  A² / (12π²)  ×  fyr^(γ-3)  ×  (k/T_s)^{-γ} / T_s
       =  A² × yr_s²  / (12π²)  ×  (k/T_yr)^{-γ}  / T_yr
```

where `yr_s = 365.25 × 86400 = 3.1558 × 10⁷ s` and `T_yr = T_s / yr_s`.

Therefore the correct variance formula in yr units is:

```
σ²  =  2 × Σ_{k=1}^{K}  A² × yr_s² / (12π²) × (k/T_yr)^{-γ} / T_yr
```

Setting σ = 1 µs = 10⁻⁶ s and solving for A:

```
σ²_unit(A=1)  =  2 × Σ_{k=1}^{30}  yr_s² / (12π²) × (k/19.6)^{-3} / 19.6
              =  7.762 × 10¹⁵  s²

A  =  10⁻⁶ / sqrt(7.762 × 10¹⁵)  =  1.135 × 10⁻¹⁴
```

**Correct answer: log₁₀A = −13.945** (approximately −14, as expected).

---

## 4. Identification of the Error in the Notebook Formula

The notebook formula **omits the factor `yr_s²`** from the variance sum.

| Version | `sigma²_unit` (A=1) | Required A | log₁₀A |
|:--------|--------------------:|-----------:|-------:|
| **Notebook (wrong)** | 7.795 | 3.582 × 10⁻⁷ | **−6.446** |
| **Correct (enterprise)** | 7.762 × 10¹⁵ | 1.135 × 10⁻¹⁴ | **−13.945** |

The notebook computes:

```python
psd_unit = (1 / (12π²)) * freqs_yr**(-gamma)   # units: yr^gamma  (NOT s² yr)
variance_unit_A1 = 2 * sum(psd_unit / Tspan_yr) # units: yr^(gamma-1) ≠ s²
```

The correct formula requires:

```python
psd_unit = (yr_s**2 / (12π²)) * freqs_yr**(-gamma)   # units: s² yr  ✓
variance_unit_A1 = 2 * sum(psd_unit / Tspan_yr)       # units: s²     ✓
```

The missing factor is `yr_s² = (365.25 × 86400)² ≈ 9.959 × 10¹⁴`, which in log₁₀
corresponds to **+7.499 dex** in variance, or **+3.750 dex** in amplitude, or **+7.499 in log₁₀A**.

Concretely: the notebook's `compute_log10A_for_target_rms` returns log₁₀A ≈ −6.45 for a
1 µs target at γ = 3. The enterprise powerlaw at log₁₀A = −6.45 injects an RMS of
**31.6 seconds**, not 1 µs — a factor of **3.2 × 10⁷** too large.

### Section 3 DM amplitude

The same `compute_log10A_for_target_rms` function is used for both RN and DM in Section 3.
Both are therefore wrong by the same 7.5 dex. There is an additional secondary issue for DM:
the function computes variance assuming all TOAs are at the reference frequency (1400 MHz),
whereas with alternating 800/1400 MHz TOAs the mean-square DM delay scale is:

```
<(fref/f)^4> = 0.5 × (1400/800)^4 + 0.5 × (1400/1400)^4 = 5.19
```

so `sqrt(5.19) = 2.28` — the actual injected DM RMS would be 2.28× larger than the
function predicts even after the yr_s² bug is fixed. However, this secondary error is
negligible compared to the 3.2 × 10⁷ primary error.

The DM amplitude convention in enterprise (`createfourierdesignmatrix_dm`) normalises the
DM signal as a time delay **at fref = 1400 MHz**, expressed in the same dimensionless-A
units as RN. The `powerlaw` prior formula is identical for both signals; only the design
matrix differs (with the `(fref/freq)²` column weighting). Therefore the amplitude
convention for the DM injection is **consistent** with enterprise — the only error is the
missing `yr_s²` factor, shared with RN.

---

## 5. Impact on CARMA32_TIME_DOMAIN_VALIDATION.md

| Section | Status | Reason |
|:--------|:-------|:-------|
| **Section 1** (whitening, γ = 4.33, log₁₀A = −14 hardcoded) | **VALID** | log₁₀A was not computed from the formula |
| **Section 2** (γ sweep at "fixed 1 µs SNR") | **INVALIDATED** | Injected RMS was ~31 s (γ=3), not 1 µs. The "fixed-SNR" sweep was at grossly wrong and non-uniform SNR. |
| **Section 3** (RN+DM joint fit) | **INVALIDATED** | Injected RN RMS ≈ 31.6 s, DM RMS ≈ 72 s. The degenerate fit and cross-correlation > 0.3 reported there are consequences of a pathological injection amplitude, not a property of the CARMA model. |

**One-line summary of invalidation:** Sections 2 and 3 of `CARMA32_TIME_DOMAIN_VALIDATION.md`
are invalidated because the amplitude formula `compute_log10A_for_target_rms` is missing a
factor of `yr_s² = (365.25 × 86400)²` in the variance integral, causing the injected signal
to be ~3 × 10⁷ µs (≈ 30 s) instead of the intended 1 µs; only Section 1 (which uses a
hardcoded log₁₀A = −14) produces valid results.
