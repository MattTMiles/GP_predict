# CARMA32Physical — Test Results Summary

**Date**: 2026-04-18  
**File**: `carma_pulsar/carma32_physical.py`  
**Test file**: `carma_pulsar/tests/test_carma32_physical.py`  
**Result**: **20/20 tests passed** ✅

---

## Test Suite Results

| Test | Description | Result |
|------|-------------|--------|
| A1 | Lyapunov residual (underdamped, no MA) | ✅ PASS |
| A2 | Lyapunov residual (nearly critical Q≈0.5) | ✅ PASS |
| A3 | Lyapunov residual (with MA coefficients) | ✅ PASS |
| A4 | P_∞ is positive definite | ✅ PASS |
| B1 | Transition matrix vs scipy.expm (several dt, underdamped) | ✅ PASS |
| B2 | Transition matrix vs scipy.expm (overdamped, degenerate poles) | ✅ PASS |
| B3 | Transition matrix → I at dt=0 | ✅ PASS |
| C1 | Finite gradients through JIT loss | ✅ PASS |
| C2 | Gradients w.r.t. all 6 parameters | ✅ PASS |
| D1 | logL higher at true params than random init | ✅ PASS |
| D2 | Optimizer (L-BFGS-B) improves logL | ✅ PASS |
| E1 | Kernel matrix PSD (underdamped) | ✅ PASS |
| E2 | Kernel matrix PSD (overdamped) | ✅ PASS |
| E3 | Kernel matrix PSD (with MA) | ✅ PASS |
| E4 | Kernel matrix PSD (with measurement noise) | ✅ PASS |
| E5 | logL finite on realistic B1855+09 data | ✅ PASS |
| F1 | Overdamped kernel values finite | ✅ PASS |
| F2 | Overdamped transition matrix finite | ✅ PASS |
| F3 | Overdamped logL finite | ✅ PASS |
| F4 | Overdamped gradients finite | ✅ PASS |

---

## Key Technical Achievements

### 1. tinygp Convention Fix
Discovered that `tinygp.to_symm_qsm` computes `K = h P A(τ) h` rather than
the standard `K = hᵀ A(τ) P h`.  Since P is symmetric, returning `A(dt)ᵀ`
from `transition_matrix` fixes this.  This was the root cause of all previous
`-inf` log-likelihood failures.

### 2. Overdamped Branch: Putzer's Algorithm
The initial Vandermonde outer-product formula failed when any two of the three
AR poles coincide (which can happen in the overdamped case when `-1/τ = λ_m`
for certain parameter combinations, e.g. τ=2, ω=1.5, Q=0.3).

Fixed by switching to **Putzer's algorithm**, which handles both distinct and
degenerate poles without branching:

    exp(Ft) = r₁I + r₂(F − λ_r I) + r₃(F − λ_r I)(F − λ_p I)

with `jnp.where` selecting the degenerate limit `I₀₂(t) = t` when `|λ_r − λ_m| < 1e-8`.
Achieves machine-precision accuracy (error < 3×10⁻¹⁵) for both underdamped
and overdamped branches.

### 3. Closed-Form Lyapunov Solution
The stationary covariance P_∞ is computed in O(1) via 4 arithmetic operations
on the AR coefficients (derived symbolically with SymPy):

    D = 2(a₀ - a₁a₂)
    P[0,0] = -a₂/(a₀D),  P[0,2] = 1/D,  P[1,1] = -1/D,  P[2,2] = -a₁/D

No iterative solver, no matrix decomposition, no `expm`.

---

## Numerical Performance

- Lyapunov residual ‖FP + PFᵀ + LLᵀ‖_F / ‖P‖_F: < 1×10⁻¹² (all test cases)
- Transition matrix error vs scipy.expm: < 3×10⁻¹⁵ (both branches)
- B1855+09 (N=226): logL = −394.6 → −378.6 after 50 L-BFGS-B steps
- JIT compilation: ✅; gradients finite through JIT: ✅

---

## Constraints Satisfied

| Constraint | Status |
|------------|--------|
| No `jnp.roots` | ✅ |
| No `jnp.linalg.eig/eigh` | ✅ |
| No `solve_continuous_lyapunov` | ✅ |
| No `jax.scipy.linalg.expm` | ✅ |
| No `tinygp.kernels.quasisep.CARMA` | ✅ |
| x64 mandatory | ✅ |
| CPU only | ✅ |
| Finite gradients via JIT | ✅ |
| `laplace_pulsar/` unmodified | ✅ |
