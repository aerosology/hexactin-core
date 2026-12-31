"""The OC update must meet the volume target whatever units the user works in.

The multiplier of the volume constraint has the unit of energy per volume, so
a fixed search interval works only for problems whose compliance happens to be
near one.
"""

import numpy as np
import pytest

from fenitop.optimize import optimality_criteria

N, VF = 5000, 0.3
DV = np.full(N, 1.0 / N)
GAIN = np.random.default_rng(1).random(N)**4 + 1e-3


def _design(scale, steps=40):
    rho = np.full(N, VF)
    for _ in range(steps):
        rho, _ = optimality_criteria(rho, np.zeros(N), np.ones(N),
                                     rho.mean() - VF, -GAIN * scale / N, DV, 0.05)
    return rho


@pytest.mark.parametrize("scale", [1e-12, 1e-6, 1e-4, 1.0, 1e6, 1e8, 1e12])
def test_volume_target_met_in_any_units(scale):
    assert _design(scale).mean() == pytest.approx(VF, abs=1e-7)


@pytest.mark.parametrize("scale", [1e-9, 1e9])
def test_design_does_not_depend_on_units(scale):
    np.testing.assert_allclose(_design(scale), _design(1.0), atol=1e-8)


@pytest.mark.parametrize("excess, expected", [(-0.5, 0.35), (0.5, 0.25)])
def test_unreachable_target_takes_the_full_move(excess, expected):
    rho, change = optimality_criteria(np.full(N, VF), np.zeros(N), np.ones(N),
                                      excess, -GAIN / N, DV, 0.05)
    np.testing.assert_allclose(rho, expected)
    assert change == pytest.approx(0.05)


def test_no_gain_and_broken_sensitivities_terminate():
    args = (np.full(N, VF), np.zeros(N), np.ones(N), 0.0)
    rho, _ = optimality_criteria(*args, np.zeros(N), DV, 0.05)
    np.testing.assert_allclose(rho, 0.25)
    with np.errstate(invalid="ignore"):
        rho, change = optimality_criteria(*args, np.full(N, np.nan), DV, 0.05)
    assert np.isnan(rho).any() or np.isnan(change)
