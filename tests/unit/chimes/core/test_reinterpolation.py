"""
`reinterpolate_dfields` must leave the hub in a self-consistent state.

SPEC-3: the method resampled the trajectories correctly but wrote `nt` and `dt`
through the `dfields` *property*, which rebuilds a fresh dict on every access.
The updates landed in a throw-away object, so the hub kept advertising the old
grid while holding arrays of the new length -- and the next `run()` walked off
the end of them with a bare `IndexError`.
"""
import warnings

import matplotlib
import numpy as np
import pytest

matplotlib.use('Agg')
warnings.filterwarnings('ignore')

import chimes as chm  # noqa: E402

NOUT = 50


@pytest.fixture
def reinterpolated():
    hub = chm.Hub('GK', verb=False)
    hub.run(NtimeOutput=NOUT, verb=False)
    return hub


def test_nt_matches_the_resampled_grid(reinterpolated):
    assert reinterpolated.get_dfields()['nt']['value'] == NOUT


def test_dt_matches_the_resampled_grid(reinterpolated):
    R = reinterpolated.get_dfields()
    assert R['dt']['value'] == pytest.approx(R['Tsim']['value'] / NOUT)


def test_every_trajectory_has_the_resampled_length(reinterpolated):
    R = reinterpolated.get_dfields()
    hub = reinterpolated
    keys = (hub.dmisc['dfunc_order']['differential']
            + hub.dmisc['dfunc_order']['statevar'])
    wrong = {k: np.shape(R[k]['value'])[0] for k in keys
             if np.shape(R[k]['value'])[0] != NOUT}
    assert not wrong, f'fields still on the old grid: {wrong}'


def test_time_is_resampled_too(reinterpolated):
    """`time` is a differential field, so the resampling loop must cover it."""
    t = np.asarray(reinterpolated.get_dfields()['time']['value'])
    assert t.shape[0] == NOUT
    assert np.all(np.diff(t[:, 0, 0, 0, 0]) > 0)


def test_run_flag_reports_the_new_last_index(reinterpolated):
    """Both entries of the `run` flag must describe the resampled grid."""
    step, tmax = reinterpolated.dflags['run']
    t = np.asarray(reinterpolated.get_dfields()['time']['value'])
    assert step == NOUT - 1
    assert tmax == pytest.approx(float(t[-1, 0, 0, 0, 0]))


def test_running_again_without_reset_raises_a_clear_error(reinterpolated):
    """The old behaviour was a bare IndexError from deep inside the solver."""
    with pytest.raises(RuntimeError, match='reinterpolated'):
        reinterpolated.run(verb=False)


def test_reset_then_run_works(reinterpolated):
    """`reset()` clears the flag and restores a runnable hub."""
    reinterpolated.reset()
    assert reinterpolated.dflags['reinterpolated'] is False
    reinterpolated.run(verb=False)
    R = reinterpolated.get_dfields()
    assert np.isfinite(np.asarray(R['time']['value'])[-1]).all()


def test_sensitivity_hubs_are_consistent():
    """`run_sensitivity` reinterpolates by default; its hubs must be coherent."""
    hub = chm.Hub('GK', verb=False)
    noutput = 40
    dhub = hub.run_sensitivity(N=3, Noutput=noutput, verb=False)
    for name, sub in dhub.items():
        R = sub.get_dfields()
        assert R['nt']['value'] == noutput, f'{name}: nt={R["nt"]["value"]}'
        assert np.shape(R['time']['value'])[0] == noutput, name


def test_no_write_through_the_dfields_property():
    """`dfields` returns a rebuilt dict; assigning into it is always a no-op."""
    import re
    import pathlib
    root = pathlib.Path(chm.__file__).parent
    pattern = re.compile(r'self\.dfields\[[^\]]+\]\[[^\]]+\]\s*=(?!=)')
    offenders = [
        f'{path.relative_to(root)}:{i}: {line.strip()}'
        for path in root.rglob('*.py')
        for i, line in enumerate(path.read_text().splitlines(), 1)
        if pattern.search(line)
    ]
    assert not offenders, 'writes through the read-only property:\n' + '\n'.join(offenders)
