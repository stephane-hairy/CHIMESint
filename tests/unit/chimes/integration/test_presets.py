"""Presets are part of the library, so they are tested like the rest of it.

SPEC-7. `test04_run_all_models_all_preset` enumerated the presets but built
every hub with `chm.Hub(model, verb=False)`, so the preset was never applied
and `plot_preset()` had nothing to draw. Passing the preset through revealed
eight broken cases out of 67. The tests below pin the two root causes, so that
a regression names its cause instead of surfacing as one opaque failure in the
big loop.
"""
import itertools
import warnings

import matplotlib
import numpy as np
import pytest

matplotlib.use('Agg')

import chimes as chm  # noqa: E402

# Kwargs of a preset plot whose value must name a field of the model. `color`
# is left out on purpose: it accepts a field name but also a matplotlib colour.
FIELD_KWARGS = ('key', 'x', 'y', 'z', 'ref', 'xaxis', 'yaxis')


def _models():
    return chm.get_available_models(Return=dict)


def _cases():
    """Every (model, preset) pair the library exposes, presets only."""
    models = _models()
    return [(m, p) for m in sorted(models) for p in models[m].get('Preset', [])]


CASES = _cases()


def _field_names(name):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        hub = chm.Hub(name, verb=False)
    return set(hub.get_dfields().keys()), hub


def _referenced_fields(spec):
    """Yield (kwarg, value) for every field-bearing entry of a plot spec.

    `nyaxis` nests its series as a list of lists, hence the flattening.
    """
    for kwarg in FIELD_KWARGS:
        if kwarg not in spec:
            continue
        value = spec[kwarg]
        if isinstance(value, str):
            yield kwarg, value
        elif isinstance(value, (list, tuple)):
            for item in itertools.chain.from_iterable(
                    v if isinstance(v, (list, tuple)) else [v] for v in value):
                if isinstance(item, str):
                    yield kwarg, item


@pytest.mark.parametrize('model', sorted(_models()))
def test_preset_plots_reference_existing_fields(model):
    """A preset must not ask for a field the model does not compute.

    `CHI::default` plotted `kappa`, which only exists in `GK`; four models
    shipped the kwargs catalogue of `__TEMPLATE__` verbatim, with `''` where a
    field name belongs. Both raise `KeyError` inside the plotting code, at a
    place that says nothing about which preset is at fault.
    """
    fields, hub = _field_names(model)
    presets = hub.dmodel.get('presets') or {}
    problems = []
    for preset, content in presets.items():
        for plotname, specs in (content.get('plots') or {}).items():
            for spec in specs:
                for kwarg, value in _referenced_fields(spec):
                    if value == '':
                        problems.append(
                            f'{model}::{preset} {plotname}[{kwarg}] is empty')
                    elif value not in fields:
                        problems.append(
                            f'{model}::{preset} {plotname}[{kwarg}]={value!r} '
                            f'is not a field of the model')
    assert not problems, '\n'.join(problems)


@pytest.mark.parametrize('model, preset', CASES, ids=[f'{m}::{p}' for m, p in CASES])
def test_preset_is_applied_and_runs(model, preset):
    """The preset reaches the hub, the run completes, the plots are drawn."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        hub = chm.Hub(model, preset=preset, verb=False)
        assert hub.dmodel['preset'] == preset
        hub.run(NstepsInput=10)
        figures, _ = hub.plot_preset(returnFig=True)
    declared = hub.dmodel['presets'][preset].get('plots') or {}
    assert bool(figures) == bool(declared)
    matplotlib.pyplot.close('all')


@pytest.mark.parametrize('preset, nprod', [
    ('Goodwin', 1), ('2Goodwin', 2), ('SimpleTri', 3), ('5Goodwin', 5),
])
def test_echimes0_inflation_follows_the_sector_dimension(preset, nprod):
    """`inflation` is a sectoral price signal, not a scalar.

    `_model_E-CHIMES0.py` had its `'inflation'` declaration commented out, so
    `fill_dimensions` never saw the field, it fell back to the library where no
    size is declared, and came out scalar. `ibasket = O.sprod(inflation,
    basket)` then broke for every preset with more than one sector, while the
    twin model `_model_E-CHIMES.py`, which keeps the declaration, worked.
    """
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        hub = chm.Hub('E-CHIMES0', preset=preset, verb=False)
        hub.run(verb=False)
        fields = hub.get_dfields()
    assert fields['Nprod']['value'] == nprod
    assert np.shape(fields['inflation']['value'])[2] == nprod
    # ibasket aggregates the sectoral inflations through the basket weights,
    # so it stays scalar and finite whatever the number of sectors.
    ibasket = fields['ibasket']['value']
    assert np.shape(ibasket)[3] == 1
    assert np.all(np.isfinite(ibasket))
