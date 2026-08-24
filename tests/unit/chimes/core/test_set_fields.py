"""`set_fields` on the parallel axis, for the list forms users actually write.

SPEC-7, found while building the tensor-equivalence test. Feeding a parallel
sweep as `list(np.linspace(...))` -- the obvious way to write one -- raised
`KeyError: 'alpha'`, naming the field as if it did not exist. The same values
as Python floats, and the same array not wrapped in `list()`, both worked.

The dispatch in `_set_fields` tested `type(vv) in [float, int]`, which is an
identity test and so False for `np.float64`, then fell to a shape comparison
that is False for a flat list, then set `Ok = True` regardless. Nothing had
been assigned to `newvalue[kk]`, and the flag said otherwise, so the deep
interpreter that exists for exactly this case was skipped.
"""
import warnings

import matplotlib
import numpy as np
import pytest

matplotlib.use('Agg')

import chimes as chm  # noqa: E402

NX = 3
VALUES = [0.01, 0.015, 0.02]


def _alpha_after(values, nx=NX):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        hub = chm.Hub('GK', verb=False)
        hub.set_fields(**{'nx': nx})
        hub.set_fields(**{'alpha': values})
        return np.squeeze(hub.get_dfields()['alpha']['value'])


def test_list_of_python_floats():
    assert np.array_equal(_alpha_after(list(VALUES)), np.array(VALUES))


def test_list_of_numpy_scalars():
    """`list(np.linspace(...))` yields np.float64, not float."""
    values = list(np.linspace(0.01, 0.02, NX))
    assert not any(type(v) is float for v in values)
    assert np.array_equal(_alpha_after(values), np.linspace(0.01, 0.02, NX))


def test_numpy_array():
    assert np.array_equal(_alpha_after(np.array(VALUES)), np.array(VALUES))


def test_the_three_spellings_agree():
    """Same numbers, three containers, one result."""
    a = _alpha_after(list(VALUES))
    b = _alpha_after(list(np.array(VALUES)))
    c = _alpha_after(np.array(VALUES))
    assert np.array_equal(a, b)
    assert np.array_equal(a, c)


def test_list_of_ints_still_works():
    """Integers take the same branch as floats and must not regress."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        hub = chm.Hub('GK', verb=False)
        hub.set_fields(**{'nx': 2})
        hub.set_fields(**{'delta': [1, 2]})
        got = np.squeeze(hub.get_dfields()['delta']['value'])
    assert np.array_equal(got, np.array([1.0, 2.0]))


def test_region_selector_still_reaches_the_deep_interpreter():
    """The nested form must keep going to `__deep_set_fields`, not to
    `_change_line`: it is a selector, not a row of values."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        hub = chm.Hub('GK', verb=False)
        hub.set_fields('alpha', 0.01)
        hub.set_fields('nr', ['France', 'USA'])
        hub.set_fields('alpha', [['nr', 'France'], 0.5])
        got = hub.get_dfields()['alpha']['value']
    assert got[0, 0, 0, 0] == 0.5
    assert got[0, 1, 0, 0] == 0.01


def test_a_list_that_matches_nothing_reports_the_real_problem():
    """It may still fail -- but not by claiming the field is missing."""
    with pytest.raises(Exception) as excinfo:
        _alpha_after(['a', 'b', 'c'])
    assert not isinstance(excinfo.value, KeyError), (
        'the unset-newvalue path is back: the failure is reported as a missing '
        'key on the field name rather than as a bad value')
