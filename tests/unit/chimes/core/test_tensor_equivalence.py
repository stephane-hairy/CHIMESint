"""`nx` parallel systems must be exactly N independent runs.

SPEC-7. The parallel axis is the library's cheapest claim and its least
verified one: a whole sensitivity study rests on `nx = N` being N separate
integrations that happen to share an array, and nothing checked that they do
not leak into each other. The deviation asked for here is exactly zero, not a
tolerance -- the two computations are the same arithmetic on the same values,
so any difference at all means the runs are coupled, or that the parameter
did not reach the slice it was meant for.
"""
import warnings

import matplotlib
import numpy as np
import pytest

matplotlib.use('Agg')

import chimes as chm  # noqa: E402

N = 8


def _run(model, nx=None, **fields):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        hub = chm.Hub(model, verb=False)
        if nx is not None:
            hub.set_fields(**{'nx': nx})
        if fields:
            hub.set_fields(**fields)
        hub.run(verb=False)
    return hub


def _dynamic_fields(hub):
    order = hub.dmisc['dfunc_order']
    return order['differential'] + order['statevar']


def _worst_gap(parallel, sequential):
    """Largest |parallel[:, i] - sequential_i[:, 0]| over every field."""
    Rp = parallel.get_dfields()
    worst, where = 0.0, None
    for key in _dynamic_fields(parallel):
        vp = np.asarray(Rp[key]['value'])
        for i, run in enumerate(sequential):
            vs = np.asarray(run.get_dfields()[key]['value'])
            gap = np.max(np.abs(vp[:, i, ...] - vs[:, 0, ...]))
            if gap > worst:
                worst, where = gap, f'{key} on run {i}'
    return worst, where


@pytest.mark.parametrize('model, field, values', [
    ('GK', 'alpha', list(np.linspace(0.01, 0.03, N))),
    ('GK', 'delta', list(np.linspace(0.04, 0.06, N))),
    ('Goodwin_example', 'alpha', list(np.linspace(0.01, 0.03, N))),
])
def test_parallel_axis_equals_sequential_runs(model, field, values):
    parallel = _run(model, nx=N, **{field: values})
    sequential = [_run(model, **{field: float(v)}) for v in values]
    worst, where = _worst_gap(parallel, sequential)
    assert worst == 0.0, f'{model}: parallel and sequential differ by {worst:.3e} on {where}'


def test_an_initial_condition_also_separates_the_runs():
    """The sweep must work on a differential's initial value, not only on
    parameters -- they take different branches in `set_fields`."""
    values = list(np.linspace(0.9, 1.1, N))
    parallel = _run('GK', nx=N, a=values)
    sequential = [_run('GK', a=float(v)) for v in values]
    worst, where = _worst_gap(parallel, sequential)
    assert worst == 0.0, f'differ by {worst:.3e} on {where}'


def test_the_runs_do_not_leak_into_each_other():
    """Changing one slice must leave the others bit-identical.

    Stronger than the comparison above: it fails even if the parallel and
    sequential integrations were coupled in the same way.
    """
    base = list(np.linspace(0.01, 0.03, N))
    moved = list(base)
    moved[3] = 0.5
    ref = _run('GK', nx=N, alpha=base)
    perturbed = _run('GK', nx=N, alpha=moved)
    Rr, Rp = ref.get_dfields(), perturbed.get_dfields()
    for key in _dynamic_fields(ref):
        vr, vp = np.asarray(Rr[key]['value']), np.asarray(Rp[key]['value'])
        untouched = [i for i in range(N) if i != 3]
        assert np.array_equal(vr[:, untouched, ...], vp[:, untouched, ...]), (
            f'{key}: perturbing run 3 changed another run')
    # and the perturbed run really did move, or the test above proves nothing
    assert not np.array_equal(np.asarray(Rr['a']['value'])[:, 3, ...],
                              np.asarray(Rp['a']['value'])[:, 3, ...])
