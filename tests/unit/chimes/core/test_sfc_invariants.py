"""Stock-flow consistency identities of E-CHIMES.

SPEC-7. The model advertises itself as "fully stock-flow consistent on both
the monetary and physical plan", and nothing in the suite checked that claim:
a run that produces numbers is a run that passes. These identities are what
consistency means here, and they are the tests that break when an operator
loses an axis or a flow is double-counted -- the trajectory stays plausible,
the books stop balancing.

Every comparison is relative to the scale of the flows being cancelled. The
identities are exact in real arithmetic, so the residual is pure floating
point: measured between 0 and 2e-16 of the flow scale, checked at 1e-12.
"""
import warnings

import matplotlib
import numpy as np
import pytest

matplotlib.use('Agg')

import chimes as chm  # noqa: E402
from chimes.libraries import Operators as O  # noqa: E402, E741

PRESETS = ['Goodwin', '2Goodwin', '5Goodwin', 'SimpleBi', 'SimpleTri']
TOL = 1e-12


@pytest.fixture(scope='module')
def runs():
    """One converged run per preset, shared by every identity below."""
    out = {}
    for preset in PRESETS:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            hub = chm.Hub('E-CHIMES', preset=preset, verb=False)
            hub.run(verb=False)
        out[preset] = hub.get_dfields()
    return out


def _rel(residual, scale):
    scale = float(np.nanmax(np.abs(scale)))
    return float(np.nanmax(np.abs(residual))) / max(scale, 1e-30)


@pytest.mark.parametrize('preset', PRESETS)
def test_the_run_is_not_degenerate(preset, runs):
    """Guards every identity below: they are trivially true on a run of zeros."""
    R = runs[preset]
    for key in ('Y', 'K', 'p', 'L'):
        assert np.nanmax(np.abs(R[key]['value'])) > 1e-6, f'{key} is flat'
        assert np.all(np.isfinite(R[key]['value'])), f'{key} is not finite'


@pytest.mark.parametrize('preset', PRESETS)
def test_intermediate_flux_matches_its_matrix(preset, runs):
    """`GammaY` and `Minter` compute the same flux by different routes.

    `GammaY = matmul(transpose(Gamma), Y)` contracts through `np.matmul`;
    `Minter = transpose(Gamma * Y)` broadcasts and then transposes. Summing
    the matrix over its second sectoral index must give the vector back. An
    axis error in `transpose` or in `matmul` separates the two.
    """
    R = runs[preset]
    residual = O.ssum2(R['Minter']['value']) - R['GammaY']['value']
    assert _rel(residual, R['GammaY']['value']) < TOL


@pytest.mark.parametrize('preset', PRESETS)
def test_investment_flux_matches_its_matrix(preset, runs):
    R = runs[preset]
    residual = O.ssum2(R['Minvest']['value']) - R['TakenforIr']['value']
    assert _rel(residual, R['TakenforIr']['value']) < TOL


@pytest.mark.parametrize('preset', PRESETS)
def test_intermediate_transactions_sum_to_the_cost_share(preset, runs):
    """Row i of `MtransactY` is what sector i pays its suppliers, so it must
    add up to `p_i Y_i gamma_i` -- the same quantity read off the cost side."""
    R = runs[preset]
    v = {k: R[k]['value'] for k in ('MtransactY', 'p', 'Y', 'gamma')}
    residual = O.ssum2(v['MtransactY']) - v['p'] * v['Y'] * v['gamma']
    assert _rel(residual, v['MtransactY']) < TOL


@pytest.mark.parametrize('preset', PRESETS)
def test_investment_transactions_sum_to_investment(preset, runs):
    """`MtransactI` is `I` split over suppliers; the split must be exhaustive."""
    R = runs[preset]
    residual = O.ssum2(R['MtransactI']['value']) - R['I']['value']
    assert _rel(residual, R['I']['value']) < TOL


@pytest.mark.parametrize('preset', PRESETS)
@pytest.mark.parametrize('matrix', ['MtransactY', 'MtransactI'])
def test_transactions_close_antisymmetrically(preset, matrix, runs):
    """Every payment is someone's receipt: summed over the whole economy, the
    transaction matrix minus its transpose is zero."""
    R = runs[preset]
    m = R[matrix]['value']
    residual = O.ssum(O.ssum2(m - O.transpose(m)))
    assert _rel(residual, m) < TOL


@pytest.mark.parametrize('preset', PRESETS)
def test_physical_flows_close_on_inventory(preset, runs):
    """What is produced is consumed, used as input, invested, or stocked."""
    R = runs[preset]
    v = {k: R[k]['value'] for k in ('Y', 'C', 'GammaY', 'TakenforIr', 'dotV')}
    residual = v['Y'] - v['C'] - v['GammaY'] - v['TakenforIr'] - v['dotV']
    assert _rel(residual, v['Y']) < TOL


@pytest.mark.parametrize('preset', PRESETS)
def test_monetary_flows_close_on_debt(preset, runs):
    """Total debt moves only through interest on the net position and payouts.

    Summing `dotD` over sectors cancels the inter-sector transactions by the
    antisymmetry above, and every wage and consumption flow cancels against
    the household side. What survives is

        sum_i dotD_i + dotDh == r (sum_i D_i + Dh) - sum_i Shareholding_i

    which is the monetary half of stock-flow consistency: no money is created
    or destroyed anywhere else in the model. Measured residual across the five
    presets: 0 to 2.0e-16 of the flow scale.
    """
    R = runs[preset]
    v = {k: R[k]['value'] for k in
         ('dotD', 'D', 'Dh', 'W', 'p', 'C', 'Shareholding', 'r', 'rD', 'wL', 'pC')}
    # `Dh` is a differential, so its derivative is read from the equation the
    # model declares for it rather than differenced from the trajectory.
    dotDh = -v['W'] + O.sprod(v['p'], v['C']) - O.ssum(v['Shareholding'])
    left = O.ssum(v['dotD']) + dotDh
    right = v['r'] * (O.ssum(v['D']) + v['Dh']) - O.ssum(v['Shareholding'])
    flows = max(float(np.nanmax(np.abs(v[k]))) for k in ('dotD', 'rD', 'wL', 'pC'))
    assert _rel(left - right, flows) < TOL
