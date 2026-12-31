"""The MMA step must not depend on units, and must keep the volume target."""

import numpy as np
import pytest

from fenitop.optimize import mma_optimizer


def _design(scale, n=600, vf=0.3, steps=40):
    """Minimize sum(gain/x): the compliance of independent bars."""
    gain = np.random.default_rng(1).random(n)**2 + 1e-2
    x = np.full(n, vf)
    old1, old2, low, upp = x.copy(), x.copy(), None, None
    for i in range(1, steps + 1):
        new, _, low, upp = mma_optimizer(
            1, n, i, x, np.full(n, 1e-3), np.ones(n), old1, old2,
            -scale * gain / x**2 / n, np.array([x.mean() - vf]),
            np.full((1, n), 1.0 / n), low, upp, 0.05)
        old2, old1, x = old1, x, new
    return x, gain


@pytest.mark.parametrize("scale", [1e-9, 1e-3, 1.0, 1e3, 1e9])
def test_volume_target_and_design_in_any_units(scale):
    x, _ = _design(scale)
    assert x.mean() == pytest.approx(0.3, abs=1e-4)
    np.testing.assert_allclose(x, _design(1.0)[0], atol=1e-6)


def test_reaches_the_known_optimum():
    x, gain = _design(1.0, steps=120)
    exact = np.sqrt(gain)
    exact *= 0.3 / exact.mean()
    assert exact.max() < 1.0
    np.testing.assert_allclose(x, exact, atol=2e-3)
