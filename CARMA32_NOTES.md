# CARMA(3,2) Physical-Root Kernel: Derivation Notes

## Overview

`CARMA32Physical` is a custom `tinygp` Quasisep subclass implementing a
CARMA(3,2) Gaussian process kernel for pulsar timing noise modelling.  It is
parameterised by *physical* AR poles (one real OU pole + one damped oscillator)
and an MA polynomial, avoiding every failure mode identified in the diagnostic
report.

---

## 1. State-Space Form

A CARMA(p,q) process satisfies (Kelly et al. 2014, eq. 1):

    α(D) x(t) = σ β(D) ε(t),     D = d/dt

For CARMA(3,2), the companion-form SDE is

    dz = F z dt + L dW,      y = hᵀ z

where

    z = [x, ẋ, ẍ]ᵀ                      (state, physical units)
    F = [[0,  1,  0],                     (drift/companion matrix)
         [0,  0,  1],
         [-a₀, -a₁, -a₂]]
    L = [0, 0, 1]ᵀ                       (noise enters last component only)
    h = σ [1, β₁, β₂]ᵀ                  (observation vector)

### AR Poles

    λ_r = -1/τ_real                      (real OU pole, timescale τ)
    λ± = -ω/(2Q) ± i ω √(1 - 1/(4Q²))  (complex pair)

    Underdamped (Q > 0.5): λ± are complex conjugates
    Overdamped  (Q < 0.5): λ± are both real negative

### AR Polynomial Coefficients (Vieta's formulas)

    a₂ = -(λ_r + λ₊ + λ₋)
    a₁ =  λ_r λ₊ + λ_r λ₋ + λ₊ λ₋
    a₀ = -λ_r λ₊ λ₋

All are real (imaginary parts cancel for conjugate pairs).

---

## 2. Lyapunov Stationary Covariance (Closed Form)

The unit-driving-noise (σ=1) stationary covariance P_∞ solves

    F P_∞ + P_∞ Fᵀ + L Lᵀ = 0

For the 3×3 companion form this yields 6 linear equations.  Solving symbolically
(verified with SymPy):

    D = 2(a₀ - a₁ a₂)          [denominator; D < 0 for stable systems]

    P[0,0] = -a₂ / (a₀ D)      P[0,1] = 0        P[0,2] = 1/D
    P[1,0] = 0                  P[1,1] = -1/D      P[1,2] = 0
    P[2,0] = 1/D                P[2,1] = 0         P[2,2] = -a₁/D

Stability condition (Routh-Hurwitz): a₀ > 0, a₁ > 0, a₂ > 0, a₁ a₂ > a₀
guarantees D < 0 and P_∞ positive definite.

The actual kernel amplitude is controlled by σ via h = σ [1, β₁, β₂]ᵀ.

---

## 3. tinygp Quasisep Convention

tinygp's `to_symm_qsm` computes the kernel as

    K(tᵢ, tⱼ) = h Pᵢₙf · A(tᵢ−tⱼ) · h     (tinygp notation, row vector @ matrix @ col vector)

The standard SSDE formula is

    K(tᵢ, tⱼ) = hᵀ A(tᵢ−tⱼ) Pᵢₙf h

Since Pᵢₙf is symmetric:

    hᵀ A Pᵢₙf h = hᵀ Pᵢₙf Aᵀ h = h Pᵢₙf Aᵀ h  ✓

Therefore **`transition_matrix` must return A(dt)ᵀ = exp(F·dt)ᵀ**, not exp(F·dt).
This was the root cause of all `-inf` log-likelihood failures in earlier versions.

---

## 4. Transition Matrix: Putzer's Algorithm

The matrix exponential exp(F dt) is computed via Putzer's algorithm (1966),
which is numerically stable for both distinct and degenerate (repeated)
eigenvalues, and requires no eigenvalue decomposition:

    exp(F dt) = r₁(t) I + r₂(t) (F − λ_r I) + r₃(t) (F − λ_r I)(F − λ_p I)

where:

    r₁(t) = e^{λ_r t}

    r₂(t) = (e^{λ_p t} - e^{λ_r t}) / (λ_p - λ_r)

    r₃(t) = e^{λ_m t} / (λ_p - λ_r) × [I₁₂(t) - I₀₂(t)]

with:

    I₁₂(t) = (e^{(λ_p - λ_m) t} - 1) / (λ_p - λ_m)        [always distinct]

    I₀₂(t) = (e^{(λ_r - λ_m) t} - 1) / (λ_r - λ_m)        [if λ_r ≠ λ_m]
            = t                                               [if λ_r = λ_m, degenerate]

The degenerate case (λ_r = λ_m, which can occur in overdamped CARMA32 when
-1/τ = λ_m = α + |β|) is handled via `jnp.where` without Python branching,
making the function fully JIT-compilable.

**Reference**: Putzer, E.J. (1966). "Avoiding the Jordan canonical form in the
discussion of linear systems with constant coefficients."
*Amer. Math. Monthly*, 73, 2–7.

The function returns **exp(F dt)ᵀ** per tinygp convention.

---

## 5. Parameters

| Field         | Type   | Description                                    |
|---------------|--------|------------------------------------------------|
| `log_tau_real`| float  | log(τ_real) [coord units]; τ = OU timescale    |
| `log_omega`   | float  | log(ω) [rad/coord unit]; oscillator frequency  |
| `log_Q`       | float  | log(Q); quality factor (Q < 0.5 → overdamped)  |
| `beta1`       | float  | MA coefficient β₁ [coord unit] (signed)        |
| `beta2`       | float  | MA coefficient β₂ [coord unit²] (signed)       |
| `log_sigma`   | float  | log(σ); driving-noise amplitude                 |
| `t_scale`     | float  | static; time normalisation (API compat, unused) |

---

## 6. Numerical Stability Notes

- Physical poles are O(1) yr⁻¹ for typical pulsars; no time normalisation needed.
- Lyapunov solution is closed-form (no iterative solver, no expm).
- Putzer avoids Vandermonde ill-conditioning near degenerate poles.
- All JAX operations are x64; `jax_enable_x64=True` is mandatory.
- No `jnp.linalg.eig`, `jnp.roots`, `expm`, or `solve_continuous_lyapunov`.

---

## References

- Kelly, B.C. et al. (2014). "Flexible and Scalable Methods for Quantifying
  Stochastic Variability in the Era of Massive Time-Domain Astronomical Data Sets."
  *ApJ*, 788, 33.  arXiv:1402.5978.

- Putzer, E.J. (1966). "Avoiding the Jordan canonical form in the discussion
  of linear systems with constant coefficients." *Amer. Math. Monthly*, 73, 2–7.

- Lentati, L. et al. (2015). "European Pulsar Timing Array limits on an
  isotropic stochastic gravitational-wave background." *MNRAS*, 453, 2576.

- tinygp documentation: https://tinygp.readthedocs.io
