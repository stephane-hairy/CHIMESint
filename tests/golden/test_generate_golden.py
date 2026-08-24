"""The generator's partial-run path is itself a place a regression can hide.

`--only` replays a subset of the models. Before SPEC-7 it wrote that subset as
the whole reference, so `--only GK` reduced golden.json to GK and every other
model stopped being checked -- silently, and with a green run to show for it.
"""
import pytest

from tests.golden.generate_golden import merge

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
