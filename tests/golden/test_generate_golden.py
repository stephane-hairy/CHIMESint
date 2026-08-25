"""The generator's partial-run path is itself a place a regression can hide.

`--only` replays a subset of the models. Before SPEC-7 it wrote that subset as
the whole reference, so `--only GK` reduced golden.json to GK and every other
model stopped being checked -- silently, and with a green run to show for it.
"""
import json
import os

import pytest

from tests.golden import _fingerprint as fp
from tests.golden.generate_golden import merge

GOLDEN_PATH = os.path.join(os.path.dirname(__file__), 'golden.json')

pytestmark = pytest.mark.golden

PREVIOUS = {
    'cases': {'GK::__default__': {'a': 1}, 'CHI::default': {'a': 2}},
    'failures': {'E-CHIMES0::2Goodwin': 'Exception: sizes'},
}


def test_untouched_cases_survive_a_partial_run():
    cases, failures = merge(PREVIOUS, {'GK::__default__': {'a': 99}}, {})
    assert cases == {'GK::__default__': {'a': 99}, 'CHI::default': {'a': 2}}
    assert failures == {'E-CHIMES0::2Goodwin': 'Exception: sizes'}


def test_a_repaired_case_moves_from_failures_to_cases():
    cases, failures = merge(PREVIOUS, {'E-CHIMES0::2Goodwin': {'a': 7}}, {})
    assert cases['E-CHIMES0::2Goodwin'] == {'a': 7}
    assert 'E-CHIMES0::2Goodwin' not in failures
    assert set(cases) == {'GK::__default__', 'CHI::default', 'E-CHIMES0::2Goodwin'}


def test_a_broken_case_moves_from_cases_to_failures():
    cases, failures = merge(PREVIOUS, {}, {'CHI::default': 'KeyError: kappa'})
    assert 'CHI::default' not in cases
    assert failures['CHI::default'] == 'KeyError: kappa'
    assert failures['E-CHIMES0::2Goodwin'] == 'Exception: sizes'


def test_an_empty_reference_is_accepted():
    cases, failures = merge({}, {'GK::__default__': {'a': 1}}, {})
    assert cases == {'GK::__default__': {'a': 1}}
    assert failures == {}


class TestPerCaseTolerance:
    """`RTOL_BY_CASE` widens the comparison for one case. It must stay narrow.

    A tolerance table is the easiest place in a golden-master suite to hide a
    failure: one line and a case stops being checked in practice. These cases
    keep it honest -- the default cannot drift, entries cannot go stale, and a
    loosened case must still catch a change that matters.
    """

    def test_the_default_tolerance_is_unchanged(self):
        """A global loosening would disarm all 67 cases at once."""
        assert fp.RTOL_DEFAULT == 1e-9

    def test_unlisted_cases_get_the_default(self):
        assert fp.rtol_for('GK::__default__') == fp.RTOL_DEFAULT

    def test_listed_cases_get_their_own(self):
        assert fp.rtol_for('Attractor1D::__default__') == 1e-7

    def test_the_table_stays_small(self):
        """Every entry is a case the safety net no longer holds at full
        strength. Three is already a lot; growth means the fingerprint or the
        model needs fixing, not the tolerance."""
        assert len(fp.RTOL_BY_CASE) <= 3, sorted(fp.RTOL_BY_CASE)

    def test_no_entry_is_looser_than_a_millionth(self):
        """Past 1e-6 the entry stops being a rounding allowance."""
        for case_id, rtol in fp.RTOL_BY_CASE.items():
            assert rtol <= 1e-6, f'{case_id} is at {rtol:g}'

    def test_every_entry_names_a_case_that_exists(self):
        """A renamed model would leave a silent no-op behind."""
        with open(GOLDEN_PATH) as f:
            recorded = json.load(f)
        known = set(recorded['cases']) | set(recorded['failures'])
        assert set(fp.RTOL_BY_CASE) <= known, sorted(set(fp.RTOL_BY_CASE) - known)

    def test_a_loosened_case_still_catches_a_real_change(self):
        """1e-7 is a rounding allowance, not an amnesty: a change of 1e-5 --
        four orders of magnitude below the RK4 mutation -- is still reported."""
        base = {'a': {'shape': [3], 'n_nonfinite': 0, 'first': [1.0],
                      'last': [2.0], 'mean': 3.0, 'std': 4.0}}
        moved = {'a': dict(base['a'], last=[2.0 * (1 + 1e-5)])}
        diffs = fp.compare(base, moved, rtol=fp.rtol_for('Attractor1D::__default__'))
        assert diffs and 'a.last' in diffs[0]

    def test_a_loosened_case_tolerates_the_measured_spread(self):
        """5.4e-9 is the largest gap the GitHub runners showed on this case."""
        base = {'a': {'shape': [3], 'n_nonfinite': 0, 'first': [1.0],
                      'last': [2.0], 'mean': 3.0, 'std': 4.0}}
        moved = {'a': dict(base['a'], last=[2.0 * (1 + 5.4e-9)])}
        assert not fp.compare(base, moved, rtol=fp.rtol_for('Attractor1D::__default__'))
        assert fp.compare(base, moved, rtol=fp.RTOL_DEFAULT)
