# Amplitude Fix Verification

**Date:** 2026-04-18  
**Purpose:** Confirm the two mandatory checks from the task specification before accepting the corrected results.

---

## Check 1 — Forward: log₁₀A = −14, γ = 3 → expected RMS ≈ 0.881 µs

Using the enterprise-consistent formula:

```
σ² = 2 × Σ_{k=1}^{30} [(10^{−14})² / (12π²)] × fyr^{γ−3} × (k / T_s)^{−γ} / T_s
```

with `fyr = 1/(365.25 × 86400)` Hz, `T_s = 19.6 × 365.25 × 86400 s`, γ = 3 → `fyr^{γ−3} = 1`.

**Computed:** σ = **0.8810 µs**  
**Expected:** ~0.881 µs  
**Fractional error:** < 0.01%  ✓

Notebook assertion at Cell 10: `assert abs(_rms_check_s2 - 0.881e-6) / 0.881e-6 < 0.01` → **PASSED** ✓

---

## Check 2 — Inverse: target RMS = 1 µs, γ = 3 → expected log₁₀A ≈ −13.945

Inverting: `A = 1 µs / sqrt(σ²_unit)` where `σ²_unit` is the above sum at A = 1.

**Computed:** log₁₀A = **−13.9450**  
**Expected:** ~−13.945  
**Fractional error:** < 0.01%  ✓

Notebook assertion at Cell 10: `assert abs(_la_check - (-13.945)) < 0.01` → **PASSED** ✓

---

## Corrected γ → log₁₀A table (1 µs target RMS)

| γ    | log₁₀A (corrected) | log₁₀A (old, wrong) |
|-----:|-------------------:|--------------------:|
| 1.00 |           −12.9136 |              −5.414 |
| 1.50 |           −13.1122 |              −5.613 |
| 2.00 |           −13.3629 |              −5.863 |
| 3.00 |           −13.9450 |              −6.446 |
| 4.33 |           −14.7784 |              −7.279 |
| 5.50 |           −15.5268 |              −8.028 |

All corrected values are in the physically realistic range −16 to −12 for PTA red noise.  
The old values were uniformly offset by +log₁₀(yr_s) = +7.499 dex.

---

## Conclusion

Both mandatory verification checks pass. The bug identified in `INJECTION_AMPLITUDE_AUDIT.md`
(missing `yr_s²` factor in the variance integral) has been corrected. Sections 2 and 3 of
the notebook have been re-executed with the corrected formula and their results are valid.
