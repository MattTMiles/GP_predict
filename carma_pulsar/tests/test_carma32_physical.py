"""Tests A–F for CARMA32Physical kernel.

All tests run CPU-only, x64.

Test A: Lyapunov residual
Test B: Transition matrix accuracy vs scipy.linalg.expm
Test C: Finite gradients through JIT-compiled loss
Test D: Injection-recovery (simulated GP realization)
Test E: PSD matrix (kernel matrix positive semi-definite)
Test F: Overdamped branch (Q < 0.5)
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['JAX_PLATFORMS'] = 'cpu'

import jax
jax.config.update('jax_enable_x64', True)

import jax.numpy as jnp
import numpy as np
import pytest
import sys
sys.path.insert(0, '/home/mattm/soft/discovery/src')

import tinygp
from carma_pulsar.carma32_physical import CARMA32Physical


def make_kernel(tau=1.0, omega=1.2, Q=2.0, b1=0.0, b2=0.0, sigma=1.0, T=20.0):
    """Helper: create a CARMA32Physical kernel with given physical parameters."""
    return CARMA32Physical(
        log_tau_real=jnp.log(tau),
        log_omega=jnp.log(omega),
        log_Q=jnp.log(Q),
        beta1=b1,
        beta2=b2,
        log_sigma=jnp.log(sigma),
        t_scale=T,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Test A: Lyapunov residual  F P + P F^T + L L^T ≈ 0
# ─────────────────────────────────────────────────────────────────────────────

class TestA_LyapunovResidual:
    def _check_residual(self, k, tol=1e-10):
        F = k.design_matrix()
        P = k.stationary_covariance()
        L = jnp.array([[0.0], [0.0], [1.0]])
        residual = F @ P + P @ F.T + L @ L.T
        max_res = float(jnp.max(jnp.abs(residual)))
        return max_res

    def test_underdamped(self):
        k = make_kernel(tau=2.0, omega=1.5, Q=3.0)
        assert self._check_residual(k) < 1e-10, "Lyapunov residual too large (underdamped)"

    def test_nearly_critical(self):
        k = make_kernel(tau=1.0, omega=2.0, Q=0.51)
        assert self._check_residual(k) < 1e-9, "Lyapunov residual too large (near-critical)"

    def test_with_ma(self):
        # MA coefficients don't affect F or P — sanity check
        k = make_kernel(tau=1.0, omega=1.2, Q=2.0, b1=0.5, b2=0.1)
        assert self._check_residual(k) < 1e-10

    def test_pinf_positive_definite(self):
        k = make_kernel()
        P = np.array(k.stationary_covariance())
        eigs = np.linalg.eigvalsh(P)
        assert np.all(eigs > 0), f"P_inf not PD, min eigenvalue = {eigs.min()}"


# ─────────────────────────────────────────────────────────────────────────────
# Test B: Transition matrix vs scipy.linalg.expm
# ─────────────────────────────────────────────────────────────────────────────

class TestB_TransitionMatrix:
    def _expm_ref(self, k, dt):
        """Reference: scipy matrix exponential."""
        from scipy.linalg import expm as scipy_expm
        F = np.array(k.design_matrix())
        return scipy_expm(F * dt)

    def test_several_dt(self):
        k = make_kernel(tau=2.0, omega=1.5, Q=3.0)
        for dt in [0.0, 0.01, 0.1, 1.0, 5.0, 10.0]:
            A_our = np.array(k.transition_matrix(jnp.array(0.0), jnp.array(dt)))
            A_ref = self._expm_ref(k, dt).T  # tinygp convention: transpose
            err = np.max(np.abs(A_our - A_ref))
            assert err < 1e-10, f"A^T error at dt={dt}: {err:.2e}"

    def test_overdamped(self):
        k = make_kernel(tau=2.0, omega=1.5, Q=0.3)  # overdamped
        for dt in [0.1, 1.0, 5.0]:
            A_our = np.array(k.transition_matrix(jnp.array(0.0), jnp.array(dt)))
            A_ref = self._expm_ref(k, dt).T
            err = np.max(np.abs(A_our - A_ref))
            assert err < 1e-9, f"A^T error (overdamped) at dt={dt}: {err:.2e}"

    def test_identity_at_dt0(self):
        k = make_kernel()
        A = np.array(k.transition_matrix(jnp.array(0.0), jnp.array(0.0)))
        assert np.allclose(A, np.eye(3), atol=1e-12), "A(0) != I"


# ─────────────────────────────────────────────────────────────────────────────
# Test C: Finite gradients through JIT-compiled loss
# ─────────────────────────────────────────────────────────────────────────────

class TestC_FiniteGradients:
    def test_gradients_finite(self):
        rng = np.random.default_rng(42)
        t = jnp.sort(jnp.array(rng.uniform(0, 20, 30)))
        y = jnp.array(rng.normal(0, 1.5, 30))
        yerr = jnp.ones(30) * 0.1

        k = make_kernel(tau=2.0, omega=1.5, Q=2.0, b1=0.3, b2=-0.1, sigma=1.5, T=20.0)

        @jax.jit
        def loss(kernel):
            gp = tinygp.GaussianProcess(kernel, t, diag=yerr**2)
            return -gp.log_probability(y)

        val, grads = jax.value_and_grad(loss)(k)
        assert jnp.isfinite(val), f"loss is not finite: {val}"
        leaves = jax.tree_util.tree_leaves(grads)
        for i, g in enumerate(leaves):
            assert jnp.all(jnp.isfinite(g)), f"gradient leaf {i} contains non-finite values"

    def test_gradients_wrt_all_params(self):
        """All 6 learnable parameters must have non-zero gradients."""
        rng = np.random.default_rng(7)
        t = jnp.sort(jnp.array(rng.uniform(0, 20, 20)))
        y = jnp.array(rng.normal(0, 1.0, 20))
        yerr = jnp.ones(20) * 0.1

        k = make_kernel(tau=1.0, omega=1.0, Q=2.0, b1=0.2, b2=0.05, sigma=1.0, T=20.0)

        @jax.jit
        def loss(kernel):
            gp = tinygp.GaussianProcess(kernel, t, diag=yerr**2)
            return -gp.log_probability(y)

        _, grads = jax.value_and_grad(loss)(k)
        param_names = ['log_tau_real', 'log_omega', 'log_Q', 'beta1', 'beta2', 'log_sigma']
        for name in param_names:
            g = getattr(grads, name)
            assert float(jnp.abs(g)) > 0, f"Zero gradient for {name}"


# ─────────────────────────────────────────────────────────────────────────────
# Test D: Injection-recovery
# ─────────────────────────────────────────────────────────────────────────────

class TestD_InjectionRecovery:
    def test_logL_increases_at_true_params(self):
        """logL at true params must exceed logL at perturbed params."""
        rng = np.random.default_rng(123)

        # True parameters
        tau_true = 2.0; omega_true = 1.0; Q_true = 3.0; sigma_true = 1.5
        T = 20.0

        # Simulate data from the GP
        t_dense = np.sort(rng.uniform(0, T, 50))
        k_true = make_kernel(tau=tau_true, omega=omega_true, Q=Q_true, sigma=sigma_true, T=T)
        gp_true = tinygp.GaussianProcess(k_true, jnp.array(t_dense), diag=1e-4)
        y_sim = gp_true.sample(jax.random.PRNGKey(42))
        yerr = jnp.ones(50) * 0.1

        t_jax = jnp.array(t_dense)

        def logL(tau, omega, Q, sigma):
            k = make_kernel(tau=tau, omega=omega, Q=Q, sigma=sigma, T=T)
            gp = tinygp.GaussianProcess(k, t_jax, diag=yerr**2)
            return float(gp.log_probability(y_sim))

        L_true = logL(tau_true, omega_true, Q_true, sigma_true)
        L_perturbed = logL(tau_true * 10, omega_true / 5, Q_true / 2, sigma_true * 3)

        assert jnp.isfinite(L_true), f"logL at true params is not finite: {L_true}"
        assert L_true > L_perturbed, (
            f"logL at true params ({L_true:.2f}) ≤ logL at perturbed params ({L_perturbed:.2f})"
        )

    def test_optimizer_improves_logL(self):
        """Gradient descent must improve the log-likelihood."""
        import scipy.optimize as spopt

        rng = np.random.default_rng(99)
        t = jnp.sort(jnp.array(rng.uniform(0, 20, 40)))
        y = jnp.array(rng.normal(0, 1.5, 40))
        yerr = jnp.ones(40) * 0.2

        T = 20.0

        @jax.jit
        def neg_logL(params):
            lt, lo, lq, ls = params
            k = CARMA32Physical(
                log_tau_real=lt, log_omega=lo, log_Q=lq,
                beta1=0.0, beta2=0.0, log_sigma=ls, t_scale=T,
            )
            gp = tinygp.GaussianProcess(k, t, diag=yerr**2)
            return -gp.log_probability(y)

        p0 = jnp.array([jnp.log(2.0), jnp.log(1.0), jnp.log(2.0), jnp.log(1.5)])
        L_init = -float(neg_logL(p0))

        val_grad = jax.value_and_grad(neg_logL)

        def obj(p):
            v, g = val_grad(jnp.array(p))
            return float(v), np.array(g)

        res = spopt.minimize(obj, np.array(p0), method='L-BFGS-B', jac=True,
                             options={'maxiter': 30})
        L_opt = -res.fun

        assert L_opt > L_init, f"Optimizer did not improve logL: {L_init:.2f} → {L_opt:.2f}"


# ─────────────────────────────────────────────────────────────────────────────
# Test E: Kernel matrix positive semi-definite
# ─────────────────────────────────────────────────────────────────────────────

class TestE_PSDMatrix:
    def _min_eigenvalue(self, k, n=30, noise=0.0):
        """Build dense K+noise*I and return minimum eigenvalue."""
        t = jnp.linspace(0.0, 20.0, n)
        gp = tinygp.GaussianProcess(k, t, diag=noise + 1e-9)
        K = np.array(gp.solver.matrix.to_dense())
        return float(np.linalg.eigvalsh(K).min())

    def test_psd_underdamped(self):
        k = make_kernel(tau=2.0, omega=1.5, Q=3.0)
        assert self._min_eigenvalue(k) > -1e-8

    def test_psd_overdamped(self):
        k = make_kernel(tau=2.0, omega=1.5, Q=0.3)
        assert self._min_eigenvalue(k) > -1e-8

    def test_psd_with_ma(self):
        k = make_kernel(tau=1.0, omega=1.2, Q=2.0, b1=0.5, b2=0.1, sigma=1.0)
        assert self._min_eigenvalue(k) > -1e-8

    def test_psd_with_noise(self):
        k = make_kernel(tau=1.0, omega=1.5, Q=2.0, sigma=1.0)
        assert self._min_eigenvalue(k, noise=0.05) > 0

    def test_logL_finite_realistic_noise(self):
        """LogL must be finite with realistic pulsar-like noise."""
        rng = np.random.default_rng(555)
        t = jnp.sort(jnp.array(rng.uniform(0, 20, 100)))
        y = jnp.array(rng.normal(0, 1.0, 100))
        yerr = jnp.ones(100) * 0.05  # 50 ns noise in us

        k = make_kernel(tau=2.0, omega=1.0, Q=3.0, sigma=1.0, T=20.0)
        gp = tinygp.GaussianProcess(k, t, diag=yerr**2)
        logL = float(gp.log_probability(y))
        assert jnp.isfinite(logL), f"logL = {logL} is not finite"


# ─────────────────────────────────────────────────────────────────────────────
# Test F: Overdamped branch (Q < 0.5)
# ─────────────────────────────────────────────────────────────────────────────

class TestF_Overdamped:
    def test_overdamped_kernel_finite(self):
        """Overdamped case (Q < 0.5) must produce finite covariance."""
        k = make_kernel(tau=1.0, omega=2.0, Q=0.25)
        P = k.stationary_covariance()
        assert jnp.all(jnp.isfinite(P)), "P_inf has non-finite entries (overdamped)"
        h = k.observation_model(0.0)
        k0 = float(h @ P @ h)
        assert k0 > 0, f"k(0) = {k0} <= 0 (overdamped)"

    def test_overdamped_transition_finite(self):
        """Transition matrix must be finite for overdamped case."""
        k = make_kernel(tau=1.0, omega=2.0, Q=0.4)
        for dt in [0.0, 0.1, 1.0, 5.0]:
            A = k.transition_matrix(jnp.array(0.0), jnp.array(dt))
            assert jnp.all(jnp.isfinite(A)), f"A^T has non-finite entries at dt={dt}"

    def test_overdamped_logL_finite(self):
        """logL must be finite for overdamped case."""
        rng = np.random.default_rng(77)
        t = jnp.sort(jnp.array(rng.uniform(0, 20, 30)))
        y = jnp.array(rng.normal(0, 1.0, 30))

        k = make_kernel(tau=1.0, omega=2.0, Q=0.3, sigma=1.0, T=20.0)
        gp = tinygp.GaussianProcess(k, t, diag=0.1)
        logL = float(gp.log_probability(y))
        assert jnp.isfinite(logL), f"logL = {logL} not finite (overdamped)"

    def test_overdamped_gradients_finite(self):
        """Gradients must be finite for overdamped case."""
        rng = np.random.default_rng(88)
        t = jnp.sort(jnp.array(rng.uniform(0, 20, 20)))
        y = jnp.array(rng.normal(0, 1.0, 20))

        k = make_kernel(tau=1.0, omega=2.0, Q=0.35, sigma=1.0, T=20.0)

        @jax.jit
        def loss(kernel):
            gp = tinygp.GaussianProcess(kernel, t, diag=0.1)
            return -gp.log_probability(y)

        val, grads = jax.value_and_grad(loss)(k)
        assert jnp.isfinite(val)
        for g in jax.tree_util.tree_leaves(grads):
            assert jnp.all(jnp.isfinite(g)), "Non-finite gradient in overdamped case"


if __name__ == '__main__':
    # Quick smoke-test run
    import traceback

    test_classes = [
        TestA_LyapunovResidual,
        TestB_TransitionMatrix,
        TestC_FiniteGradients,
        TestD_InjectionRecovery,
        TestE_PSDMatrix,
        TestF_Overdamped,
    ]

    passed = failed = 0
    for cls in test_classes:
        obj = cls()
        for attr in dir(obj):
            if attr.startswith('test_'):
                try:
                    getattr(obj, attr)()
                    print(f'  ✓ {cls.__name__}.{attr}')
                    passed += 1
                except Exception as e:
                    print(f'  ✗ {cls.__name__}.{attr}: {e}')
                    traceback.print_exc()
                    failed += 1

    print(f'\n{passed} passed, {failed} failed')
