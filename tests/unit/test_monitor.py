import numpy as np

from uplift.monitor import psi


def test_psi_identical_distributions_near_zero():
    rng = np.random.default_rng(0)
    x = rng.normal(size=1000)
    assert psi(x, x) < 0.01
