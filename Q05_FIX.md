# Q = 0.5 NaN Fix in CARMA32Physical

**Branch:** `carma32-injection-recovery`  
**File patched:** `carma_pulsar/carma32_physical.py`  
**Related change:** `carma_pulsar/single_pulsar_rn.py`

---

## Summary

At exactly Q = 0.5, the CARMA(3,2) oscillator pair is **critically damped**: the discriminant
`disc_arg = 1 − 1/(4Q²) = 0`, so `λ_plus = λ_minus` (both equal `−ω/(2Q)`).
This caused `transition_matrix` to return an all-NaN matrix, making `log_probability = −∞`
and preventing the sampler from exploring the Q ≈ 0.5 region.

---

## Root Cause 1 — `d12 = 0` in the Putzer r3 integral

The Putzer algorithm computes:

```python
int_12 = (jnp.exp(d12 * t) - 1.0) / d12    # 0/0 = nan when d12=0
```

where `d12 = λ_plus − λ_minus`. At Q = 0.5, `d12 = 0`, so this is `0/0`.

### Fix

Use the L'Hôpital limit `lim_{d→0} (exp(dt)−1)/d = t` with a **safe denominator** pattern:

```python
tol = 1e-8
d12_safe = jnp.where(jnp.abs(d12) < tol, jnp.ones_like(d12), d12)
int_12_distinct   = (jnp.exp(d12 * t) - 1.0) / d12_safe   # never 0/0
int_12_degenerate = t
int_12 = jnp.where(jnp.abs(d12) < tol, int_12_degenerate, int_12_distinct)
```

The same pattern was applied to `d02` (which had the same latent bug) and to `d01` in the `r2`
computation (which hits zero when `λ_real = λ_plus`, a coincidence possible with unlucky
default parameters).

**Critical JAX pitfall:** `jnp.where(cond, safe_val, nan_expr)` does **not** suppress NaN
because XLA evaluates both branches eagerly.  The safe denominator must be substituted
*before* the division, not selected after.

---

## Root Cause 2 — Infinite gradient of `beta` at Q = 0.5

Even with the `transition_matrix` fix, `jax.grad` returns NaN at *exactly* Q = 0.5.

`beta = ω * sqrt(disc_arg)` has `d(beta)/d(log_Q) = ω / (2 sqrt(disc_arg)) * 2 → ∞` as
Q→0.5 (sqrt branch point).  Although the kernel value K(τ; Q) is smooth and differentiable
at Q = 0.5 (finite numerical derivative ~0.73), JAX cannot see the cancellation that makes
the result finite — it propagates the infinite Jacobian of `beta` as NaN.

### Fix

Avoid seeding the sampler at exactly Q = 0.5.  `make_starts` now uses `Q = 0.501` as the
near-critical starting point instead of Q = 0.5.  The sampler never evaluates at Q = 0.5
exactly (measure-zero), so this does not affect inference.

---

## Verification

| Test | Result |
|------|--------|
| `k(0,0)` finite at Q = 0.5 | ✓ 3.060 (was NaN) |
| Continuity: Q ∈ {0.49, 0.499, 0.50, 0.501, 0.51} monotone | ✓ |
| `transition_matrix` no NaN at Q = 0.5 | ✓ |
| `jax.grad` finite at Q = 0.501 and Q = 0.499 | ✓ (~0.728) |

---

## Files Changed

- **`carma_pulsar/carma32_physical.py`**: safe-denominator fix for `d01`, `d02`, `d12` in
  `transition_matrix`; updated docstring to describe underdamped / overdamped / critically-damped cases.
- **`carma_pulsar/single_pulsar_rn.py`**: `Q_grid` changed from `[0.5, 2.0, 10.0]` to
  `[0.501, 2.0, 10.0]`; Q ≥ 2 start restriction removed (was a workaround for this bug);
  comment explains the branch-point gradient issue.
- **`carma_pulsar/single_pulsar_rn_dm.py`**: docstring updated ("5 diverse starts" → "10 diverse starts").
