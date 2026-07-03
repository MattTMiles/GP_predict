"""CARMA(3,2) kernel with physical-root parameterisation.

This module implements a custom tinygp Quasisep subclass for a CARMA(3,2)
process — one real AR pole (OU component) plus one damped-oscillator pair —
with MA polynomial β(s) = 1 + β₁s + β₂s².

Crucially, it avoids ALL of the failure modes identified in the diagnostic:
  * No jnp.roots / np.roots
  * No jnp.linalg.eig / eigh
  * No jax.scipy.linalg.solve_continuous_lyapunov / expm
  * No tinygp.kernels.quasisep.CARMA or CARMA.from_quads

Instead, the state-space matrices are constructed from closed-form analytic
expressions derived once symbolically and hard-coded here.

Mathematical background
-----------------------
A CARMA(p,q) process x(t) is the stationary solution to the SDE

    α(D) x(t) = σ β(D) ε(t),     D = d/dt

where α(s) = sᵖ + αₚ₋₁ sᵖ⁻¹ + … + α₀ and β(s) = β₀ + β₁ s + … + βᵣ sʳ,
r ≤ p−1.  The state vector z(t) ∈ ℝᵖ in companion form is

    z(t) = [x(t), x'(t), …, x^{(p−1)}(t)]ᵀ

satisfying  dz = F z dt + L dW,  where
    F = [[0, 1, 0, …], [0, 0, 1, …], …, [−α₀, −α₁, …, −αₚ₋₁]],
    L = [0, 0, …, 1]ᵀ   (noise enters only the last component).

The observation is  y = hᵀ z  where  h = [β₀, β₁, …, βᵣ, 0, …, 0].

For CARMA(3,2), p=3, q=2:
    AR polynomial: α(s) = (s − λ_r)(s² − (λ₊ + λ₋)s + λ₊λ₋)
    where λ_r = −1/τ_real  and  λ± = −ω/(2Q) ± i ω√(1 − 1/(4Q²))
    MA polynomial: β(s) = β₀ + β₁ s + β₂ s²  (β₀ ≡ 1 by convention)

tinygp Quasisep convention  (KEY: different from standard SSDE)
---------------------------------------------------------------
tinygp's to_symm_qsm computes the kernel as:
    K(tᵢ, tⱼ) = h Pᵢₙf · A(tᵢ−tⱼ) · h     for tᵢ > tⱼ

where the product is in the order (row vector) @ (matrix) @ (column vector).

The standard state-space formula is:
    K(tᵢ, tⱼ) = hᵀ A(tᵢ−tⱼ) Pᵢₙf h           (standard)

Since Pᵢₙf is symmetric:
    hᵀ A Pᵢₙf h = hᵀ Pᵢₙf Aᵀ h = h Pᵢₙf Aᵀ h   ✓

Therefore, transition_matrix must return A(dt)ᵀ = exp(F·dt)ᵀ
so that h Pᵢₙf Aᵀ h gives the correct covariance.  Verified numerically.

Lyapunov solution (Section A, Kelly+14 / derived symbolically)
-----------------------------------------------------------------
The stationary covariance P_∞ solves  F P + P Fᵀ + L Lᵀ = 0.
Solving the 6 linear equations (upper triangle) for p=3 yields:

    D = 2(a₀ − a₁a₂)     [always < 0 for stable systems]

    P[0,0] = −a₂ / (a₀ · D)     P[0,1] = 0      P[0,2] = 1/D
    P[1,1] = −1/D               P[1,2] = 0       P[2,2] = −a₁/D

Note: D < 0 for stable systems (Routh-Hurwitz: a₀ > 0, a₁ > 0, a₂ > 0,
a₁a₂ > a₀), so all diagonal entries are positive.

This is the unit-driving-noise (σ=1) stationary covariance.  The actual
σ enters via the observation vector h = σ·[β₀, β₁, β₂].

Transition matrix (companion form, Vandermonde eigenvectors)
-------------------------------------------------------------
For a companion matrix F with distinct eigenvalues λ₀, λ₁, λ₂, the
eigenvector matrix is the Vandermonde matrix V[i,j] = λⱼⁱ, so

    exp(F·dt) = V · diag(exp(λ_k·dt)) · V⁻¹

The columns of V⁻¹ have the closed form (Lagrange interpolation):

    Vinv[k, j] = ∏_{m≠k}(λⱼ−λₘ) / ∏_{m≠k}(λₖ−λₘ)

For k = real pole (index 0) and the complex pair (indices 1,2):
    c_r = [α²+β², −2α, 1] / ((λ_r−α)²+β²)      [all real]
    c_p = [λ₋ λ_r, −(λ₋+λ_r), 1] / ((λ₊−λ_r)(λ₊−λ₋))  [complex]

The full matrix is then:
    A(dt) = V_r ⊗ c_r · e^{λ_r dt} + 2 Re[V_p ⊗ c_p · e^{λ_p dt}]

where V_r = [1, λ_r, λ_r²]ᵀ and V_p = [1, λ₊, λ₊²]ᵀ.

Since tinygp needs Aᵀ, we return A(dt)ᵀ.

Numerical stability
-------------------
The physical poles are in yr⁻¹ and are O(1) for physically reasonable
pulsar timing noise models (τ ~ 0.1..100 yr, ω ~ 0.01..100 rad/yr).
No time normalisation is needed when working in year units.  This is
unlike the second-unit case where poles ~1e-8 cause catastrophic
cancellation in Vandermonde entries.

The t_scale parameter is retained as a static field for compatibility
and for potential use in future extensions.

Overdamped branch (Q < 0.5)
-----------------------------
When Q < 0.5 the discriminant 1 − 1/(4Q²) < 0 and the oscillator pair
splits into two real poles. The general 3-pole Vandermonde sum handles this
naturally: all three poles are real, so no complex cancellation is required.
The same code path works for both branches without any if-statements.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import equinox as eqx
from tinygp.kernels.quasisep import Quasisep

# Type alias
JAXArray = jax.Array


class CARMA32Physical(Quasisep):
    """CARMA(3,2) kernel parameterised by physical roots.

    The process has three AR poles:
      - one real pole at  λ_r = −1/τ_real   (OU component, timescale τ_real)
      - one complex pair  λ± = −ω/(2Q) ± i ω √(1 − 1/(4Q²))
        (damped oscillator, angular frequency ω, quality factor Q)

    and MA polynomial β(s) = 1 + β₁ s + β₂ s²  (β₀ = 1 absorbed into σ).

    The kernel covariance function is:
        K(τ) = σ² [β₀, β₁, β₂] P_unit exp(F·τ) [β₀, β₁, β₂]ᵀ

    where P_unit is the unit-driving-noise stationary covariance.

    **tinygp convention**: transition_matrix returns exp(F·dt)ᵀ so that
    the tinygp framework computes K(τ) = h P A(τ) h = h P exp(F·τ)ᵀ h
    = hᵀ exp(F·τ) P h = K_true(τ).  (See module docstring.)

    Parameters
    ----------
    log_tau_real : float
        log(τ_real) in physical coordinate units (same units as X inputs).
    log_omega : float
        log(ω) where ω is in rad/[same units as X].
    log_Q : float
        log(Q), quality factor (any Q > 0; Q < 0.5 → overdamped branch).
    beta1 : float
        MA coefficient β₁ (signed).  Units: [coord unit].
    beta2 : float
        MA coefficient β₂ (signed).  Units: [coord unit]².
    log_sigma : float
        log(σ), driving-noise amplitude in physical units.
    t_scale : float
        Time normalisation factor (static, not used in computation).
        Retained for API compatibility.  Default 1.0.
    """

    log_tau_real: JAXArray | float
    log_omega: JAXArray | float
    log_Q: JAXArray | float
    beta1: JAXArray | float
    beta2: JAXArray | float
    log_sigma: JAXArray | float
    t_scale: float = eqx.field(static=True, default=1.0)

    # ------------------------------------------------------------------
    # Physical parameters (derived, not stored — computed on the fly)
    # ------------------------------------------------------------------

    def _physical(self):
        """Return (tau_real, omega, Q, sigma) in physical units."""
        tau_real = jnp.exp(self.log_tau_real)
        omega    = jnp.exp(self.log_omega)
        Q        = jnp.exp(self.log_Q)
        sigma    = jnp.exp(self.log_sigma)
        return tau_real, omega, Q, sigma

    def _poles(self):
        """Return (lambda_real, lambda_plus, lambda_minus) in physical units.

        Poles are in rad/[coord unit] (same units as 1/X inputs).

        For Q > 0.5: lambda_plus has a positive imaginary part (underdamped).
        For Q < 0.5: both lambda_plus and lambda_minus are real negative
                     (overdamped); we keep them as complex type.
        """
        tau_real, omega, Q, _ = self._physical()

        lambda_real = -1.0 / tau_real + 0j

        alpha = -omega / (2.0 * Q)
        disc_arg = 1.0 - 1.0 / (4.0 * Q**2)
        # complex sqrt: for Q>0.5, disc_arg>0 → beta is real positive
        #               for Q<0.5, disc_arg<0 → beta is pure imaginary
        beta = omega * jnp.sqrt(disc_arg + 0j)

        lambda_plus  = alpha + 1j * beta
        lambda_minus = alpha - 1j * beta

        return lambda_real, lambda_plus, lambda_minus

    def _ar_coefficients(self):
        """AR polynomial coefficients from the physical poles.

        α(s) = (s − λ_r)(s − λ₊)(s − λ₋) = s³ + a₂ s² + a₁ s + a₀

        By Vieta's formulas:
            a₂ = −(λ_r + λ₊ + λ₋)
            a₁ = λ_r·λ₊ + λ_r·λ₋ + λ₊·λ₋
            a₀ = −λ_r·λ₊·λ₋

        All values are real (imaginary parts cancel for conjugate pairs).

        Returns
        -------
        a0, a1, a2 : real scalars
        """
        lr, lp, lm = self._poles()
        a2 = -jnp.real(lr + lp + lm)
        a1 =  jnp.real(lr*lp + lr*lm + lp*lm)
        a0 = -jnp.real(lr*lp*lm)
        return a0, a1, a2

    # ------------------------------------------------------------------
    # Required Quasisep abstract methods
    # ------------------------------------------------------------------

    def design_matrix(self) -> JAXArray:
        """3×3 companion matrix of the AR polynomial (physical units).

        F = [[0, 1, 0],
             [0, 0, 1],
             [−a₀, −a₁, −a₂]]

        This is the drift matrix of the SDE dz = Fz dt + L dW.
        Eigenvalues of F are exactly the three AR poles in physical units.
        """
        a0, a1, a2 = self._ar_coefficients()
        return jnp.array(
            [[0.0,  1.0,  0.0],
             [0.0,  0.0,  1.0],
             [-a0, -a1, -a2]],
            dtype=jnp.float64,
        )

    def stationary_covariance(self) -> JAXArray:
        """Unit-driving-noise stationary covariance P_unit.

        Solves  F P + P Fᵀ + L Lᵀ = 0  (unit sigma, L = [0,0,1]ᵀ)
        using the closed-form solution (derived symbolically with SymPy):

            D = 2(a₀ − a₁a₂)        [denominator, < 0 for stable systems]

            P[0,0] = −a₂ / (a₀ · D)
            P[0,1] = 0
            P[0,2] = 1/D
            P[1,1] = −1/D
            P[1,2] = 0
            P[2,2] = −a₁/D

        The actual kernel amplitude comes from σ² via the observation vector
        h = σ·[β₀, β₁, β₂], so K(0) = σ² · h_unit Pᵤₙᵢₜ hᵤₙᵢₜ.

        Reference: Kelly et al. (2014), Appendix A, equation for CARMA(3,*)
        in companion form; also verified symbolically with SymPy.

        Notes
        -----
        For stable AR polynomials (Routh-Hurwitz: a₀ > 0, a₁ > 0, a₂ > 0,
        a₁a₂ > a₀), the denominator D < 0, making all diagonal entries
        positive and P_∞ positive definite.

        These are physical AR coefficients (poles in yr⁻¹), ensuring the
        Lyapunov solution is in physical state coordinates consistent with
        observation_model and transition_matrix.
        """
        a0, a1, a2 = self._ar_coefficients()
        D = 2.0 * (a0 - a1 * a2)  # negative for stable processes

        p00 = -a2 / (a0 * D)
        p02 =  1.0 / D
        p11 = -1.0 / D
        p22 = -a1 / D

        return jnp.array(
            [[p00, 0.0, p02],
             [0.0, p11, 0.0],
             [p02, 0.0, p22]],
            dtype=jnp.float64,
        )

    def observation_model(self, X: JAXArray) -> JAXArray:
        """Observation vector h = σ · [β₀, β₁, β₂].

        The state vector z = [x(t), ẋ(t), ẍ(t)] lives in physical units.
        The observation is y = hᵀ z = σ(β₀ x + β₁ ẋ + β₂ ẍ).

        With β₀ = 1 (absorbed into σ), h = σ · [1, β₁, β₂].

        Parameters
        ----------
        X : ignored (stationary process)

        Returns
        -------
        h : shape (3,) array
        """
        del X
        sigma = jnp.exp(self.log_sigma)
        return sigma * jnp.array(
            [1.0, self.beta1, self.beta2], dtype=jnp.float64
        )

    def transition_matrix(self, X1: JAXArray, X2: JAXArray) -> JAXArray:
        """Transpose of the matrix exponential exp(F · dt)ᵀ.

        **tinygp convention**: returns exp(F·dt)ᵀ, NOT exp(F·dt).
        This ensures tinygp's kernel formula  K(τ) = h Pᵢₙf A(τ) h
        equals the correct CARMA covariance  K(τ) = hᵀ exp(F·τ) Pᵢₙf h.
        (See module docstring for derivation.)

        The matrix exponential is computed via the general 3-pole Vandermonde
        eigenvector decomposition, which works for both underdamped (Q > 0.5,
        complex conjugate pair) and overdamped (Q < 0.5, all-real poles)
        branches without any conditional logic:

            exp(F·dt) = Σₖ  Vₖ ⊗ cₖ · e^{λₖ dt}

        where for each pole λₖ:
            Vₖ = [1, λₖ, λₖ²]ᵀ
            cₖ = [λⱼλₘ, −(λⱼ+λₘ), 1] / ((λₖ−λⱼ)(λₖ−λₘ))   {j,m} ≠ k

        (Lagrange interpolation / Vandermonde inverse column formula.)

        For underdamped Q: imaginary parts cancel exactly in the complex sum.
        For overdamped Q: all poles are real, so the result is trivially real.
        We take jnp.real() at the end in both cases.

        The function returns exp(F·dt)ᵀ to conform to tinygp convention.

        Parameters
        ----------
        X1, X2 : scalar arrays
            Physical time coordinates (same units as log_tau_real, log_omega).
            dt = X2 - X1 must be >= 0.

        Returns
        -------
        A_T : shape (3, 3) float64 array = exp(F · dt)ᵀ
        """
        dt = X2 - X1   # physical time step
        lr, lp, lm = self._poles()   # all complex-typed; lr is real-valued

        # Putzer's algorithm for exp(F·dt) given eigenvalues [lr, lp, lm].
        # This is numerically stable and handles degenerate (repeated) poles
        # without branching, unlike the Vandermonde outer-product approach.
        #
        # exp(F·dt) = r1·I + r2·(F−lr·I) + r3·(F−lr·I)(F−lp·I)
        #
        # where:
        #   r1 = e^{lr·t}
        #   r2 = (e^{lp·t} − e^{lr·t}) / (lp − lr)       [or t·e^{lr·t} if lp=lr]
        #   r3 = solution of r3' = lm·r3 + r2, r3(0)=0
        #
        # r2 (stable for lp ≠ lr; degenerate limit handled via jnp.where):
        #   d01 = lp − lr
        #   r2 = (e^{lp·t} − e^{lr·t}) / d01
        #
        # r3 (all-distinct case, lm ≠ lp and lm ≠ lr):
        #   r3 = e^{lm·t} / d01 · [(e^{(lp−lm)·t}−1)/(lp−lm) − (e^{(lr−lm)·t}−1)/(lr−lm)]
        #
        # Degenerate case (lr = lm, lp ≠ lr):
        #   r3 = e^{lm·t} / d01 · [(e^{(lp−lm)·t}−1)/(lp−lm) − t]
        #   (the (e^{(lr-lm)*t}-1)/(lr-lm) integral degenerates to t)
        #
        # We implement this with jnp.where for JIT compatibility.
        # For underdamped (Q > 0.5, lp,lm complex conjugate): all 3 distinct → all-distinct formula.
        # For overdamped (Q < 0.5, all real): lr may equal lm → d02 degenerate formula.
        # For critically damped (Q = 0.5 exactly): lp = lm → d12 degenerate formula.
        # Imaginary parts cancel in the final matrix; we take jnp.real() at end.
        #
        # Reference: Putzer (1966), "Avoiding the Jordan canonical form in
        #            the discussion of linear systems with constant coefficients."
        #            Amer. Math. Monthly 73, 2-7.

        F   = self.design_matrix()              # (3,3) float64
        I3  = jnp.eye(3, dtype=jnp.float64)
        t   = dt + 0j                           # complex scalar for mixed arithmetic

        r1  = jnp.exp(lr * t)
        elp = jnp.exp(lp * t)
        elm = jnp.exp(lm * t)
        elr = jnp.exp(lr * t)

        # --- r2 ---
        d01 = lp - lr
        # r2 = (e^{lp*t} - e^{lr*t}) / (lp-lr); degenerates to t*e^{lr*t} when lp=lr.
        # Safe-denominator pattern: replace d01 with 1 when |d01|<tol before dividing.
        tol_r2 = 1e-8
        d01_safe = jnp.where(jnp.abs(d01) < tol_r2, jnp.ones_like(d01), d01)
        r2_distinct   = (elp - elr) / d01_safe
        r2_degenerate = t * elr
        r2 = jnp.where(jnp.abs(d01) < tol_r2, r2_degenerate, r2_distinct)

        # --- r3: all-distinct formula ---
        d02 = lr - lm   # lr - lm
        d12 = lp - lm   # lp - lm
        # integral of e^{(lr-lm)*s} from 0 to t = (e^{d02*t}-1)/d02 ; degenerates to t when d02→0
        # integral of e^{(lp-lm)*s} from 0 to t = (e^{d12*t}-1)/d12 ; degenerates to t when d12→0
        #   (d12=0 occurs at Q=0.5 exactly, where the oscillator pair is critically damped and
        #    λ_plus = λ_minus; the degenerate limit follows from L'Hôpital: lim_{d→0}(e^{dt}-1)/d = t)
        #
        # NOTE: jnp.where evaluates BOTH branches eagerly (XLA semantics), so we cannot guard
        # the division by selecting a NaN-free branch after the fact.  Instead we replace d02/d12
        # with a safe denominator (1.0 when degenerate) before dividing, then select the result.
        tol_r3 = 1e-8
        d02_safe = jnp.where(jnp.abs(d02) < tol_r3, jnp.ones_like(d02), d02)
        d12_safe = jnp.where(jnp.abs(d12) < tol_r3, jnp.ones_like(d12), d12)

        int_02_distinct   = (jnp.exp(d02 * t) - 1.0) / d02_safe   # safe: d02_safe≠0 always
        int_02_degenerate = t
        int_12_distinct   = (jnp.exp(d12 * t) - 1.0) / d12_safe   # safe: d12_safe≠0 always
        int_12_degenerate = t

        # Use jnp.where to select the correct branch for each integral.
        int_02 = jnp.where(jnp.abs(d02) < tol_r3, int_02_degenerate, int_02_distinct)
        int_12 = jnp.where(jnp.abs(d12) < tol_r3, int_12_degenerate, int_12_distinct)

        # r3 = e^{lm*t} / d01 * (int_12 - int_02); reuse d01_safe to avoid 0/0 when all poles equal
        r3 = elm / d01_safe * (int_12 - int_02)

        # --- Cayley-Hamilton reconstruction ---
        M1 = F - jnp.real(lr) * I3     # (F − lr·I), using real part (lr is real-valued)
        M2 = F - jnp.real(lp) * I3 - jnp.imag(lp) * 1j * I3   # hmm, need complex
        # Keep as complex 3x3:
        M1c = F.astype(complex) - lr * jnp.eye(3, dtype=complex)
        M2c = F.astype(complex) - lp * jnp.eye(3, dtype=complex)

        A_c = r1 * I3.astype(complex) + r2 * M1c + r3 * (M1c @ M2c)
        A = jnp.real(A_c).astype(jnp.float64)
        return A.T   # tinygp convention: return transpose
