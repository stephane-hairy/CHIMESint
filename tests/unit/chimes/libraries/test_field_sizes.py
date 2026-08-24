"""
Sizes declared in the field library must survive the import-time normalisation.

SPEC-2: `_def_fields` completed every field's `size` to a 2-entry list, but the
branch handling "no size declared" also caught the 2-entry declarations and
replaced them with the scalar default. The eight inter-sectoral coupling
matrices -- the core of the multisectoral engine -- were silently made scalar.
"""
import warnings

import matplotlib
import pytest

matplotlib.use('Agg')
warnings.filterwarnings('ignore')

from chimes.libraries import _def_fields as df  # noqa: E402
from chimes.libraries.fields_library import ADDITIONAL_FIELDS  # noqa: E402

# The inter-sectoral coupling matrices, plus the two-axis declarations that go
# with them. Every one of these is declared with two entries in fields_library.
MATRIX_FIELDS = [
    'Gamma', 'Xi', 'Mgamma', 'Mxi', 'Minter', 'Minvest', 'MtransactY', 'MtransactI',
]

DEFAULT_SIZE = ['__ONE__', '__ONE__']


def _declared_sizes():
    """Map field name -> `size` as written in fields_library, last declaration wins."""
    out = {}
    for group in ADDITIONAL_FIELDS.values():
        for key, spec in group.items():
            out[key] = list(spec['size']) if 'size' in spec else None
    return out


@pytest.mark.parametrize('key', MATRIX_FIELDS)
def test_matrix_fields_keep_their_two_sectoral_axes(key):
    """A field declared ['Nprod', 'Nprod'] stays a matrix after normalisation."""
    assert df._DFIELDS[key]['size'] == ['Nprod', 'Nprod']


def test_mixed_two_entry_declaration_is_preserved():
    """['Nprod', '__ONE__'] is an explicit column vector, not a missing size."""
    assert df._DFIELDS['C']['size'] == ['Nprod', '__ONE__']


def test_one_entry_declaration_is_completed_on_the_right():
    """['Nprod'] means "vector along the first sectoral axis"."""
    assert df._DFIELDS['basket']['size'] == ['Nprod', '__ONE__']


def test_field_without_declared_size_gets_the_scalar_default():
    assert df._DFIELDS['inflation']['size'] == DEFAULT_SIZE


def test_every_declared_size_survives_normalisation():
    """No declaration in the library may be silently discarded."""
    lost = {
        key: (declared, df._DFIELDS[key]['size'])
        for key, declared in _declared_sizes().items()
        if declared is not None and key in df._DFIELDS
        and df._DFIELDS[key]['size'] != (declared + DEFAULT_SIZE[len(declared):])
    }
    assert not lost, f'declared sizes overwritten during normalisation: {lost}'


def test_normalisation_is_idempotent():
    """Re-running the completion on already-normalised fields changes nothing."""
    before = {k: list(v['size']) for k, v in df._DFIELDS.items()}
    again = df._normalize_sizes({k: {'size': list(v)} for k, v in before.items()})
    assert {k: v['size'] for k, v in again.items()} == before


def test_three_sectoral_axes_are_rejected():
    """The engine has exactly two sectoral axes; a third must raise, not truncate."""
    with pytest.raises(ValueError, match='at most 2'):
        df._normalize_sizes({'bogus': {'size': ['Nprod', 'Nprod', 'Nprod']}})


def test_empty_and_missing_size_are_both_defaulted():
    got = df._normalize_sizes({'a': {'size': []}, 'b': {}, 'c': {'size': None}})
    assert all(v['size'] == DEFAULT_SIZE for v in got.values())
