"""
Field validation must actually run when a model is loaded.

SPEC-4: the whole type/units checking block of `_complete_DFIELDS` sat inside a
triple-quoted string -- roughly 50 lines of dead code. `check=True` checked
nothing, `dfail` was filled and never read, and a model was free to declare any
unit string it liked.
"""
import warnings

import matplotlib
import pytest

matplotlib.use('Agg')
warnings.filterwarnings('ignore')

from chimes._config import config  # noqa: E402
from chimes.libraries import _def_fields as df  # noqa: E402

ALLOWED_UNITS = ['Units', 'y', '$', 'C', 'Tc', 'Humans', 'W', 'L', '']


@pytest.fixture(autouse=True)
def strict():
    """Run each case under 'raise', restoring whatever the user had configured.

    Set through the backing store on purpose: `config.set_value` persists to
    `chimes/config.yml`, which a test has no business rewriting.
    """
    previous = config.get_current('_CHECK_FIELDS')
    config._config_data['_CHECK_FIELDS']['current'] = 'raise'
    yield
    config._config_data['_CHECK_FIELDS']['current'] = previous


def _check(**spec):
    """Validate a single synthetic field, isolated from the real library."""
    return df._complete_DFIELDS({'myfield': dict(spec)}, complete=False, check=True)


def test_unknown_base_unit_is_rejected():
    with pytest.raises(Exception) as err:
        _check(units='Carbon')
    msg = str(err.value)
    assert 'myfield' in msg, 'the message must name the offending field'
    assert 'Carbon' in msg, 'the message must quote the offending value'
    assert all(u in msg for u in ('Units', 'Humans', 'Tc')), 'and list what is allowed'


def test_unknown_base_unit_with_exponent_is_rejected():
    with pytest.raises(Exception, match='Carbon'):
        _check(units='Carbon.y^{-1}')


@pytest.mark.parametrize('units', [
    '',
    'y',
    '$',
    'Units.y^{-1}',
    '$.Humans^{-1}.y^{-1}',
    'C',
    'Tc',
])
def test_well_formed_units_pass(units):
    _check(units=units)


@pytest.mark.parametrize('units', [
    'y^{-1',        # unclosed brace
    'y^{a}',        # non-numeric exponent
    'units',        # right base unit, wrong case
    '$.Unit^{-1}',  # 'Unit' is not 'Units'
])
def test_malformed_units_are_rejected(units):
    with pytest.raises(Exception):
        _check(units=units)


def test_wrong_type_is_rejected():
    """`value` is declared numeric; a string must not slip through."""
    with pytest.raises(Exception) as err:
        _check(value='abc')
    assert 'myfield' in str(err.value)


def test_warn_mode_downgrades_to_a_warning():
    config._config_data['_CHECK_FIELDS']['current'] = 'warn'
    with pytest.warns(UserWarning, match='Carbon'):
        _check(units='Carbon')


def test_off_mode_is_silent():
    config._config_data['_CHECK_FIELDS']['current'] = 'off'
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        _check(units='Carbon')


def test_every_offending_field_is_reported_at_once():
    """One load must not need N round-trips to surface N bad fields."""
    with pytest.raises(Exception) as err:
        df._complete_DFIELDS(
            {'a': {'units': 'Carbon'}, 'b': {'units': 'Joule'}},
            complete=False, check=True)
    msg = str(err.value)
    assert 'a' in msg and 'b' in msg and 'Carbon' in msg and 'Joule' in msg


def test_library_is_clean():
    """Every field shipped in the library passes its own validation."""
    df._complete_DFIELDS(df._DFIELDS, complete=False, check=True)


def test_allowed_lists_do_not_grow_on_repeated_calls():
    """`_complete_DFIELDS` used to append the default to `allowed` on every call."""
    defaults = getattr(df, '_def_fields__DEFAULTFIELDS', None) or getattr(df, '__DEFAULTFIELDS')
    before = len(defaults['units']['allowed'])
    for _ in range(3):
        df._complete_DFIELDS({'x': {'units': 'y'}}, complete=False, check=True)
    assert len(defaults['units']['allowed']) == before


def test_a_model_overriding_a_library_field_is_validated():
    """The one case SPEC-4 was written for: `Emission` already exists in the library.

    Fields a model declares are only merged into the checked dict when the library
    does not know them, so an override -- the usual way a model states its own
    units -- reached the engine unvalidated.
    """
    from chimes._core_functions._hub_set import load_complete_DFIELDS
    assert 'Emission' in df._DFIELDS, 'precondition: the field must already be known'
    dmodel = {'logics': {'statevar': {
        'Emission': {'func': lambda x: x, 'units': 'Carbon.y^{-1}'}}}}
    with pytest.raises(Exception, match='Carbon'):
        load_complete_DFIELDS(dmodel)


def test_a_model_declaring_a_new_field_is_validated():
    from chimes._core_functions._hub_set import load_complete_DFIELDS
    dmodel = {'logics': {'statevar': {
        '__spec4_new_field__': {'func': lambda x: x, 'units': 'Joule'}}}}
    with pytest.raises(Exception, match='Joule'):
        load_complete_DFIELDS(dmodel)


def test_all_models_load():
    """The 26 published models must still load with validation switched on."""
    import chimes as chm
    failures = {}
    for name in sorted(chm.get_available_models(Return=True)['Short Documentation'].keys()):
        try:
            chm.Hub(name, verb=False)
        except Exception as exc:                                   # noqa: BLE001
            failures[name] = f'{type(exc).__name__}: {exc}'[:200]
    assert not failures, failures
