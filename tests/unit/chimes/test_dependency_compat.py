"""
CHIMES must import and run on NumPy 2 and Plotly 6.

SPEC-6: `np.float_` was removed in NumPy 2.0, so `import chimes` raised
`AttributeError` outright; and Plotly removed the `titlefont` axis property,
which is the single cause of the only two failing tests in the suite.
"""
import pathlib
import re
import warnings

import matplotlib
import numpy as np
import pytest

matplotlib.use('Agg')
warnings.filterwarnings('ignore')

import chimes as chm  # noqa: E402

PKG = pathlib.Path(chm.__file__).resolve().parent

# Aliases removed in NumPy 2.0. Matched as whole attribute accesses so that e.g.
# `np.float64` and `np.product_of_things` are not false positives.
REMOVED_NUMPY_ALIASES = [
    'float_', 'NaN', 'Inf', 'Infinity', 'infty', 'alltrue', 'sometrue',
    'product', 'cumproduct', 'object_0', 'unicode_', 'string_', 'bool8',
    'int0', 'uint0', 'round_', 'issubsctype', 'set_string_function',
]

# Plotly properties removed in v6.
REMOVED_PLOTLY_PROPERTIES = ['titlefont', 'titleside', 'titleposition']


def _python_sources(root):
    return [p for p in root.rglob('*.py') if '__pycache__' not in p.parts]


@pytest.mark.parametrize('alias', REMOVED_NUMPY_ALIASES)
def test_no_removed_numpy_alias_in_the_package(alias):
    pattern = re.compile(r'\bnp\.' + re.escape(alias) + r'\b')
    hits = [f'{p.relative_to(PKG)}:{i}: {line.strip()}'
            for p in _python_sources(PKG)
            for i, line in enumerate(p.read_text().splitlines(), 1)
            if pattern.search(line)]
    assert not hits, hits


@pytest.mark.parametrize('alias', REMOVED_NUMPY_ALIASES)
def test_no_removed_numpy_alias_in_the_models(alias):
    pattern = re.compile(r'\bnp\.' + re.escape(alias) + r'\b')
    hits = [f'{p.relative_to(PKG)}:{i}: {line.strip()}'
            for p in _python_sources(PKG / 'models')
            for i, line in enumerate(p.read_text().splitlines(), 1)
            if pattern.search(line)]
    assert not hits, hits


@pytest.mark.parametrize('prop', REMOVED_PLOTLY_PROPERTIES)
def test_no_removed_plotly_property(prop):
    hits = [f'{p.relative_to(PKG)}:{i}: {line.strip()}'
            for p in _python_sources(PKG / 'plots')
            for i, line in enumerate(p.read_text().splitlines(), 1)
            if re.search(r'\b' + re.escape(prop) + r'\b', line)]
    assert not hits, hits


def test_declared_types_survive_numpy_2():
    """The type tuples that referenced np.float_ must name types that exist."""
    from chimes._core_functions._utils import _LTYPES
    from chimes.libraries import _def_fields as df
    defaults = getattr(df, '__DEFAULTFIELDS')
    for entry in (tuple(_LTYPES), defaults['value']['type']):
        for t in entry:
            assert isinstance(t, type), t
    assert np.float64 in tuple(_LTYPES)
    assert np.float64 in defaults['value']['type']


def test_numpy_scalars_are_still_accepted_as_field_values():
    """np.float64 values must pass validation, whichever NumPy is installed."""
    from chimes.libraries import _def_fields as df
    df._complete_DFIELDS({'k': {'value': np.float64(1.5)}}, complete=False, check=True)
    df._complete_DFIELDS({'k': {'value': np.int_(2)}}, complete=False, check=True)


def test_nyaxis_plot_renders():
    """The plot that `titlefont` broke. Exercised for real, not just grepped."""
    hub = chm.Hub('GK', verb=False)
    hub.run(verb=False)
    fig = chm.Plots.nyaxis(hub, y=[['employment'], ['omega']], returnFig=True)
    assert fig is not None


def test_cloudpickle_is_a_declared_dependency():
    """SPEC-6: it is imported but was missing from the requirements."""
    import tomllib
    root = PKG.parent
    with open(root / 'pyproject.toml', 'rb') as f:
        deps = ' '.join(tomllib.load(f)['project']['dependencies']).lower()
    assert 'cloudpickle' in deps
