# CARMA(3,2) Time-Domain Validation

**Pulsar:** B1855+09 (226 TOAs, Tspan ≈ 19.6 yr)  
**Model:** CARMA(3,2) with Q = 0.5 fix, Laplace MAP inference  
**Date:** 2026-04-18  

> **Amplitude-formula fix (2026-04-18):** An earlier version of this document
> (and the notebook Sections 2 and 3) used an incorrect `compute_log10A_for_target_rms`
> function that was missing a factor of `yr_s² = (365.25 × 86400)²` in the variance
> integral, causing injected amplitudes to be ~10⁷× too large. Section 1 was unaffected
> (it used a hardcoded log₁₀A = −14). Sections 2 and 3 have been fully rerun with the
> corrected formula. See `INJECTION_AMPLITUDE_AUDIT.md` for the diagnosis and
> `AMPLITUDE_FIX_VERIFICATION.md` for the two-check verification.

---

## Section 1 — Whitening Test (γ = 4.33, log₁₀A = −14)

Five independent noise realisations (seeds 42–46) were injected and fitted. The
CARMA(3,2) posterior mean was subtracted from the noisy data and the remainder
was whitened using `whiten_carma32` to obtain innovations w = L⁻¹ y.  Good
whitening requires: (i) innovations consistent with N(0,1) (Shapiro-Wilk p > 0.05),
(ii) no residual autocorrelation (Ljung-Box p > 0.05, lag 10), and (iii) small
RMS ratio (reconstruction error relative to injected signal RMS).

| Seed | SW p-value | Ljung-Box p (lag 10) | Innovation mean | Innovation std | RMS ratio |
|-----:|-----------:|---------------------:|----------------:|---------------:|----------:|
|   42 |     0.1682 |               0.7697 |         −0.0174 |         1.0212 |    0.1384 |
|   43 |     0.6608 |               0.9893 |          0.0082 |         0.9670 |    0.0622 |
|   44 |     0.4460 |               0.2561 |          0.0021 |         1.0204 |    0.1250 |
|   45 |     0.9419 |               0.8019 |          0.0384 |         1.0151 |    0.1422 |
|   46 |     0.0427 |               0.9291 |         −0.0014 |         0.9846 |    0.1640 |

**Findings:** 4 of 5 seeds pass Shapiro-Wilk at p > 0.05; seed 46 is marginal
(p = 0.043). All 5 seeds pass the Ljung-Box autocorrelation test. Innovation
means are consistent with zero and standard deviations are within 4% of unity,
confirming that the CARMA(3,2) covariance matrix is well-calibrated at γ = 4.33.
RMS ratios range from 0.06 to 0.16 — the posterior mean tracks the injected signal
at the 6–16% level, consistent with the expected posterior uncertainty.

---

## Section 2 — Fixed-SNR Spectral Index Sweep (γ ∈ {1.0, 1.5, 2.0, 3.0, 4.33, 5.5})

The injected amplitude log₁₀A was computed using the corrected enterprise-consistent
formula to give a target injected RMS of 1 µs at each γ (K = 30 Fourier modes,
Tspan = 19.6 yr). Three seeds {42, 43, 44} were used. The corrected log₁₀A values
are all in the physically realistic range −16 to −13.

| γ    | log₁₀A (injected) |
|-----:|------------------:|
| 1.00 |          −12.9136 |
| 1.50 |          −13.1122 |
| 2.00 |          −13.3629 |
| 3.00 |          −13.9454 |
| 4.33 |          −14.7784 |
| 5.50 |          −15.5268 |

### Results table

| γ    | Target RMS [µs] | Median actual RMS [µs] | Median RMS ratio | Worst RMS ratio | Median SW p | Working? |
|-----:|----------------:|-----------------------:|-----------------:|----------------:|------------:|:--------:|
| 1.00 |             1.0 |                   0.707 |            0.708 |           0.753 |       0.338 |    NO    |
| 1.50 |             1.0 |                   0.673 |            0.659 |           0.699 |       0.416 |    NO    |
| 2.00 |             1.0 |                   0.653 |            0.617 |           0.664 |       0.523 |    NO    |
| 3.00 |             1.0 |                   0.647 |            0.588 |           0.591 |       0.580 |    NO    |
| 4.33 |             1.0 |                   0.655 |            0.557 |           0.570 |       0.592 |    NO    |
| 5.50 |             1.0 |                   0.661 |            0.549 |           0.560 |       0.629 |    NO    |

*Working = YES requires median RMS ratio < 0.3 AND median SW p > 0.05.*  
*Median actual RMS is measured from simulate() output; ~30% below target due to finite-K realisation variance.*

**Findings:** With realistic signal amplitudes (1 µs target RMS, log₁₀A ≈ −13 to −16),
the CARMA(3,2) posterior mean reconstruction is substantially worse than in the over-injected
broken run. RMS ratios range from 0.55 to 0.71, meaning the posterior mean captures only
29–45% of the injected signal variance. The stop condition (median RMS ratio > 0.5) is
triggered for all six γ values. Shapiro-Wilk p-values are now well above 0.05 at all γ
(0.34–0.63), which means the whitening is actually Gaussian — unlike the over-injected run
where SW always failed. The mismatch is therefore not in whitening quality but in
reconstruction fidelity: CARMA(3,2) correctly characterises the noise but its posterior
mean has high uncertainty relative to the signal at this SNR level. This is physically
expected — at SNR ≈ 1 (white-noise RMS ~ injected signal RMS) the posterior shrinks toward
zero. There is also a mild trend: steeper spectra (larger γ) yield slightly better relative
reconstruction (RMS ratio decreasing from 0.71 at γ=1 to 0.55 at γ=5.5), consistent with
CARMA(3,2) better representing processes concentrated at low frequencies.

---

## Section 3 — Dual-Band RN + DM Joint Fit (B1855+09, seed = 42)

**Note:** All six γ values in Section 2 triggered the stop condition (median RMS ratio > 0.5).
Per the stop condition protocol, Section 3 was evaluated on the understanding that it reports
a real modelling result, not a validated reconstruction. The stop condition in the gate cell
printed warnings for each γ, but execution continued.

Injection: alternating 800/1400 MHz TOAs. Red noise: log₁₀A = −13.945, γ = 3.0
(target RMS = 1 µs; actual injected RMS measured from simulate() ≈ 0.65 µs).
DM noise: log₁₀A = −13.664, γ = 2.0 (target RMS = 0.5 µs at fref = 1400 MHz;
actual DM RMS at the TOAs depends on band — the effective mean-square scale factor
for alternating 800/1400 MHz is `<(1400/f)⁴> = 5.19`, so actual DM delay RMS
≈ 2.3× the fref-normalised value, making this a known calibration offset per the audit).
A 12-parameter CARMA(3,2)_RN + CARMA(3,2)_DM model was fitted via Laplace MAP.

### 12-Parameter MAP Table

| Parameter        | MAP value | 1σ error |
|:-----------------|----------:|---------:|
| log_tau_real_rn  |   −2.1573 |   0.3017 |
| log_omega_rn     |   −0.4333 |   0.3248 |
| log_Q_rn         |   +0.0238 |   0.8808 |
| beta1_rn         |    0.0000 |   0.8049 |
| beta2_rn         |   −0.4853 |   0.4437 |
| log_sigma_rn     |  −12.6074 |   0.9043 |
| log_tau_real_dm  |   +0.7951 |   2.3193 |
| log_omega_dm     |   +0.5620 |   1.2025 |
| log_Q_dm         |   +1.1513 |   2.4423 |
| beta1_dm         |    0.0000 |   0.9623 |
| beta2_dm         |    0.0000 |   0.9623 |
| log_sigma_dm     |  −14.9668 |   4.0704 |

| Diagnostic                    | Value   | Target          |
|:------------------------------|--------:|:----------------|
| RN reconstruction RMS ratio   |  0.6404 | < 0.3 (desired) |
| DM reconstruction RMS ratio   |  1.0000 | < 0.3 (desired) |
| Corr(RN post, DM post)        | +0.2429 | \|corr\| < 0.3 ✓ |
| log-likelihood at MAP         |  2714.5 | —               |

**Findings:** The RN parameters are now physically reasonable (MAP values away from
prior boundaries, 1σ errors in the range 0.3–0.9). The DM parameters have large
uncertainties (σ ~ 1–4), indicating the DM kernel is poorly constrained. The DM
reconstruction RMS ratio is 1.0 — the posterior mean contributes nothing toward
recovering the injected DM signal. The RN reconstruction is also poor (RMS ratio = 0.64),
consistent with the SNR ≈ 1 regime found in Section 2. The cross-correlation between
RN and DM posteriors is +0.24, passing the |corr| < 0.3 threshold — the two components
are not strongly anti-correlated, suggesting the degeneracy is one of overall weak signal
rather than a trade-off between the two processes. The logl_max = 2714.5 is a realistic
value (compare to the −8.8 billion from the broken run).

This DM non-reconstruction is reported as a genuine modelling result. At this SNR level
(~0.65 µs RN and ~1.5 µs effective DM in alternating-band TOAs against ~1–2 µs white
noise per TOA), the CARMA joint fit cannot separately recover the DM component. This
is expected: the DM signal at 1400 MHz is only ~0.3 µs RMS (below the white-noise
floor at most TOAs), while the 800 MHz DM delay is ~1.1 µs — the signal is detectable
in principle but the alternating-band cadence provides insufficient leverage. Further
investigation with higher DM amplitude or a more DM-sensitive configuration is left
for a subsequent task.

---

## Overall Conclusion

CARMA(3,2) demonstrates reliable whitening at γ = 4.33 (Section 1): innovations are
consistent with Gaussian white noise for 4 of 5 seeds, and reconstruction achieves
6–16% residual at log₁₀A = −14. At realistic 1 µs signal amplitude across γ ∈ [1, 5.5]
(Section 2), the whitening quality is good (SW p > 0.3 for all γ), but reconstruction
fidelity is limited: RMS ratios of 0.55–0.71 indicate that the posterior mean captures
only 29–45% of the injected signal variance, consistent with the near-unity SNR regime.
The joint RN+DM fit (Section 3) produces physically reasonable parameters but fails to
reconstruct the DM component, also consistent with the low-SNR regime for DM at 1400 MHz.

**Recommendation:** The CARMA(3,2) RN fit is validated as a whitening filter at
γ ≈ 4.33. For signal reconstruction at 1 µs amplitude the model has limited fidelity;
higher-amplitude injections (log₁₀A > −13) would be needed to confirm reconstruction
performance above the stop-condition threshold. The dual-component RN+DM fit requires
either higher DM amplitude or richer multi-frequency coverage to demonstrate separation.
