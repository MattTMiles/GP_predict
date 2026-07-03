"""Enterprise-based signal injection utilities.

These utilities are the canonical injection path for the CARMA injection-recovery
tests, matching the HSYMT infrastructure. They are treated as a fixed dependency —
do not modify them.

Usage
-----
Build an enterprise PTA, then call::

    residuals = simulate(pta, params, sparse_cholesky=False)
    set_residuals(psr, residuals[0])

For single-pulsar PTAs there are no common signals, so sparse_cholesky=False
is correct and avoids the sksparse dependency at call time.
"""

import numpy as np
import scipy.linalg as sl
import scipy.sparse as ss
from sksparse.cholmod import cholesky
from enterprise.signals import signal_base, selections, white_signals, gp_signals, utils
import enterprise.signals.parameter as parameter
from enterprise.signals.gp_signals import get_timing_model_basis, BasisGP
from enterprise.signals.parameter import function


def simulate(pta, params, sparse_cholesky=True):
    """Simulate residuals from an enterprise PTA object drawn from its GP priors."""
    delays, ndiags, fmats, phis = (pta.get_delay(params=params),
                                   pta.get_ndiag(params=params),
                                   pta.get_basis(params=params),
                                   pta.get_phi(params=params))

    gpresiduals = []
    if pta._commonsignals:
        if sparse_cholesky:
            cf = cholesky(ss.csc_matrix(phis))
            gp = np.zeros(phis.shape[0])
            gp[cf.P()] = np.dot(cf.L().toarray(), np.random.randn(phis.shape[0]))
        else:
            gp = np.dot(sl.cholesky(phis, lower=True), np.random.randn(phis.shape[0]))
        i = 0
        for fmat in fmats:
            j = i + fmat.shape[1]
            gpresiduals.append(np.dot(fmat, gp[i:j]))
            i = j
        assert len(gp) == i
    else:
        for fmat, phi in zip(fmats, phis):
            if phi is None:
                gpresiduals.append(0)
            elif phi.ndim == 1:
                gpresiduals.append(np.dot(fmat, np.sqrt(phi) * np.random.randn(phi.shape[0])))
            else:
                raise NotImplementedError

    whiteresiduals = []
    for delay, ndiag in zip(delays, ndiags):
        if ndiag is None:
            whiteresiduals.append(0)
        elif isinstance(ndiag, signal_base.ShermanMorrison):
            n = np.diag(ndiag._nvec)
            for j, s in zip(ndiag._jvec, ndiag._slices):
                n[s, s] += j
            whiteresiduals.append(delay + np.dot(sl.cholesky(n, lower=True), np.random.randn(n.shape[0])))
        elif ndiag.ndim == 1:
            whiteresiduals.append(delay + np.sqrt(ndiag) * np.random.randn(ndiag.shape[0]))
        else:
            raise NotImplementedError

    return [np.array(g + w) for g, w in zip(gpresiduals, whiteresiduals)]


def simulate_split(pta, params, sparse_cholesky=False):
    """Like simulate(), but also returns the GP and white components separately.

    Returns
    -------
    residuals : list of (N,) arrays — total (GP + white) residuals, one per pulsar
    gpresiduals : list of (N,) arrays — GP-only component (zero white noise)
    """
    delays, ndiags, fmats, phis = (pta.get_delay(params=params),
                                   pta.get_ndiag(params=params),
                                   pta.get_basis(params=params),
                                   pta.get_phi(params=params))

    gpresiduals = []
    if pta._commonsignals:
        if sparse_cholesky:
            cf = cholesky(ss.csc_matrix(phis))
            gp = np.zeros(phis.shape[0])
            gp[cf.P()] = np.dot(cf.L().toarray(), np.random.randn(phis.shape[0]))
        else:
            gp = np.dot(sl.cholesky(phis, lower=True), np.random.randn(phis.shape[0]))
        i = 0
        for fmat in fmats:
            j = i + fmat.shape[1]
            gpresiduals.append(np.dot(fmat, gp[i:j]))
            i = j
        assert len(gp) == i
    else:
        for fmat, phi in zip(fmats, phis):
            if phi is None:
                gpresiduals.append(np.zeros(fmat.shape[0]))
            elif phi.ndim == 1:
                gpresiduals.append(np.dot(fmat, np.sqrt(phi) * np.random.randn(phi.shape[0])))
            else:
                raise NotImplementedError

    whiteresiduals = []
    for delay, ndiag in zip(delays, ndiags):
        if ndiag is None:
            whiteresiduals.append(np.zeros_like(gpresiduals[0]))
        elif isinstance(ndiag, signal_base.ShermanMorrison):
            n = np.diag(ndiag._nvec)
            for j, s in zip(ndiag._jvec, ndiag._slices):
                n[s, s] += j
            whiteresiduals.append(delay + np.dot(sl.cholesky(n, lower=True), np.random.randn(n.shape[0])))
        elif ndiag.ndim == 1:
            whiteresiduals.append(delay + np.sqrt(ndiag) * np.random.randn(ndiag.shape[0]))
        else:
            raise NotImplementedError

    residuals = [np.array(g + w) for g, w in zip(gpresiduals, whiteresiduals)]
    return residuals, [np.array(g) for g in gpresiduals]


def set_residuals(psr, y):
    """Set timing residuals on a pulsar object.

    Handles both enterprise.pulsar.Pulsar (TEMPO2-backed, uses _residuals/_isort)
    and enterprise_extensions FeatherPulsar (stores residuals directly as an array).
    """
    if hasattr(psr, '_residuals'):
        psr._residuals[psr._isort] = y
    else:
        # FeatherPulsar: residuals is a plain array in __dict__; replace it
        import numpy as np
        psr.residuals = np.asarray(y)


@function
def tm_prior(weights, toas, variance=1e40):
    return weights * variance * len(toas)


def TimingModel(coefficients=False, name="linear_timing_model",
                use_svd=False, normed=True, prior_variance=1e40):
    basis = get_timing_model_basis(use_svd, normed)
    prior = tm_prior(variance=prior_variance)
    BaseClass = BasisGP(prior, basis, coefficients=coefficients, name=name)
    class TimingModel(BaseClass):
        signal_type = "basis"
        signal_name = "linear timing model"
        signal_id = name + "_svd" if use_svd else name
    return TimingModel


def build_rn_pta(psr, components=30):
    """Build a minimal single-pulsar RN-only enterprise PTA.

    Parameters
    ----------
    psr : enterprise FeatherPulsar
    components : int
        Number of Fourier components for red noise.

    Returns
    -------
    pta : enterprise.signals.signal_base.PTA
    Tspan : float
        Time span in seconds.
    """
    Tspan = psr.toas.max() - psr.toas.min()
    selection = selections.Selection(selections.by_backend)
    efac = parameter.Constant(1.0)
    equad = parameter.Constant(-8.0)
    log10_A_rn = parameter.Uniform(-18, -11)
    gamma_rn = parameter.Uniform(0, 7)

    tm = TimingModel(coefficients=False, prior_variance=1e-14)
    ef = white_signals.MeasurementNoise(efac=efac, selection=selection)
    eq = white_signals.TNEquadNoise(log10_tnequad=equad, selection=selection)
    pl_rn = utils.powerlaw(log10_A=log10_A_rn, gamma=gamma_rn)
    rn = gp_signals.FourierBasisGP(spectrum=pl_rn, components=components,
                                    Tspan=Tspan, name='rednoise')

    s = tm + ef + eq + rn
    model = s(psr)
    pta = signal_base.PTA([model])
    pta.set_default_params({})
    return pta, Tspan


def build_rn_dm_pta(psr, components=30):
    """Build a minimal single-pulsar RN+DM enterprise PTA.

    Uses gp_signals.BasisGP with utils.createfourierdesignmatrix_dm for
    the DM block, matching the enterprise_extensions.blocks.dm_noise_block
    pattern.

    Parameters
    ----------
    psr : enterprise FeatherPulsar
    components : int
        Number of Fourier components for both RN and DM.

    Returns
    -------
    pta : enterprise.signals.signal_base.PTA
    Tspan : float
        Time span in seconds.
    """
    Tspan = psr.toas.max() - psr.toas.min()
    selection = selections.Selection(selections.by_backend)
    efac = parameter.Constant(1.0)
    equad = parameter.Constant(-8.0)

    log10_A_rn = parameter.Uniform(-18, -11)
    gamma_rn = parameter.Uniform(0, 7)
    log10_A_dm = parameter.Uniform(-18, -11)
    gamma_dm = parameter.Uniform(0, 7)

    tm = TimingModel(coefficients=False, prior_variance=1e-14)
    ef = white_signals.MeasurementNoise(efac=efac, selection=selection)
    eq = white_signals.TNEquadNoise(log10_tnequad=equad, selection=selection)

    pl_rn = utils.powerlaw(log10_A=log10_A_rn, gamma=gamma_rn)
    rn = gp_signals.FourierBasisGP(spectrum=pl_rn, components=components,
                                    Tspan=Tspan, name='rednoise')

    pl_dm = utils.powerlaw(log10_A=log10_A_dm, gamma=gamma_dm)
    dm_basis = utils.createfourierdesignmatrix_dm(nmodes=components, Tspan=Tspan)
    dm = gp_signals.BasisGP(pl_dm, dm_basis, name='dm_gp')

    s = tm + ef + eq + rn + dm
    model = s(psr)
    pta = signal_base.PTA([model])
    pta.set_default_params({})
    return pta, Tspan
