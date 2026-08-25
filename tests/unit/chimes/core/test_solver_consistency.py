"""
State variables must agree with the differential variables stored beside them.

At every stored index `i`, re-evaluating a state variable's own logic from the
values stored at `i` has to reproduce exactly what the solver wrote at `i`.

Before SPEC-1 this failed: `get_func_dydt` handed its working buffer back by
reference, the later RK stages rebound its entries, and the solver stored the
buffer as seen from the *last* stage. With `rk1` the effect was a clean one-step
lag; with `rk4` it was an inconsistent intermediate stage.

See SPEC-1 in SPEC-REMEDIATION.md.
"""
import warnings

import matplotlib
import numpy as np
import pytest

matplotlib.use('Agg')
warnings.filterwarnings('ignore')

import chimes as chm  # noqa: E402

MODELS = ['Goodwin_example_short', 'GK', 'Lorenz_Attractor', 'E-CHIMES', 'CHI']
SOLVERS = ['rk1', 'rk4']


def _recompute(hub, key):
    """Re-evaluate `key`'s logic from everything stored at the same time indices."""
    R = hub.get_dfields()
    time_varying = set(hub.dmisc['dfunc_order']['differential']) \
        | set(hub.dmisc['dfunc_order']['statevar'])
    kwargs = {}
    for arg in R[key]['kargs']:
        value = R[arg]['value']
        # Parameters carry no time axis and broadcast against (nt, nx, nr, d1, d2).
        kwargs[arg] = value if arg in time_varying else value[np.newaxis, ...]
    return R[key]['func'](**kwargs)


@pytest.mark.parametrize('model', MODELS)
@pytest.mark.parametrize('solver', SOLVERS)
def test_statevars_match_stored_differentials(model, solver):
    hub = chm.Hub(model, verb=False)
    hub.run(verb=False, solver=solver)
    R = hub.get_dfields()

    worst = (None, 0.0)
    for key in hub.dmisc['dfunc_order']['statevar']:
        stored = np.asarray(R[key]['value'], dtype=float)
        expected = np.asarray(_recompute(hub, key), dtype=float)
        assert stored.shape == expected.shape, f'{key}: shape drift'

        finite = np.isfinite(stored) & np.isfinite(expected)
        assert np.array_equal(np.isfinite(stored), np.isfinite(expected)), \
            f'{key}: non-finite entries do not coincide'
        if not finite.any():
            continue
        scale = np.max(np.abs(expected[finite]))
        if scale == 0:
            continue
        rel = np.max(np.abs(stored[finite] - expected[finite])) / scale
        if rel > worst[1]:
            worst = (key, rel)

    assert worst[1] < 1e-12, (
        f'{model}/{solver}: state variable {worst[0]!r} disagrees with the '
        f'differential variables stored at the same indices by {worst[1]:.3e} '
        f'(relative). State variables must be evaluated at the accepted step.'
    )


@pytest.mark.parametrize('model', ['GK', 'E-CHIMES'])
def test_default_run_matches_compute_statevar_end(model):
    """The default path now equals the explicit recompute-at-the-end path."""
    a = chm.Hub(model, verb=False)
    a.run(verb=False)
    b = chm.Hub(model, verb=False)
    b.run(verb=False, ComputeStatevarEnd=True)
    Ra, Rb = a.get_dfields(), b.get_dfields()
    for key in a.dmisc['dfunc_order']['statevar']:
        np.testing.assert_allclose(
            Ra[key]['value'], Rb[key]['value'], rtol=1e-12, atol=0.0,
            err_msg=f'{model}: {key} differs between the default run and '
                    f'ComputeStatevarEnd=True')


@pytest.mark.parametrize('model', ['Goodwin_example_short', 'Lorenz_Attractor'])
def test_resuming_matches_a_single_run(model):
    """`run(steps=n)` twice must give the same trajectory as one full run."""
    full = chm.Hub(model, verb=False)
    full.set_fields(Tsim=10, dt=0.1, verb=False)
    full.run(verb=False)

    stepwise = chm.Hub(model, verb=False)
    stepwise.set_fields(Tsim=10, dt=0.1, verb=False)
    nt = stepwise.get_dfields()['nt']['value']
    stepwise.run(verb=False, steps=nt // 2)
    stepwise.run(verb=False, steps=nt)

    Rf, Rs = full.get_dfields(), stepwise.get_dfields()
    for key in (full.dmisc['dfunc_order']['differential']
                + full.dmisc['dfunc_order']['statevar']):
        np.testing.assert_allclose(
            Rf[key]['value'], Rs[key]['value'], rtol=1e-12, atol=0.0,
            err_msg=f'{model}: {key} differs between a full run and a resumed run')
