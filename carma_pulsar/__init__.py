"""True CARMA(p,q) fitting for pulsar timing noise.

Uses tinygp.kernels.quasisep.CARMA with a single AR polynomial,
giving physically interpretable SDE coefficients.
"""

from .kernels import build_carma_kernel, CARMA_CONFIGS
from .models import model_carma, inject_signal_carma
from .laplace import carma_laplace_fit
from .diagnostics import (
    extract_ar_roots,
    carma_psd,
    compare_carma_fourier,
    print_roots,
    bic,
    fit_powerlaw_to_psd,
    carma32_psd,
    carma32_local_power_law,
    whiten_carma32,
)
from .carma32_physical import CARMA32Physical
