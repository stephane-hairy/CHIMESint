"""
Golden-master regression test.

Replays every (model, preset) case and compares a compact fingerprint of the
trajectories against `golden.json`. Any change in the numerics shows up here,
with the field name and the size of the drift -- not a bare `False`.

Run with     pytest -m golden
Skip with    pytest -m "not golden"

Regenerating the reference is a deliberate act, see `generate_golden.py`.
"""
import json
import os
import warnings

import matplotlib
import pytest

matplotlib.use('Agg')
warnings.filterwarnings('ignore')

from tests.golden import _fingerprint as fp  # noqa: E402

GOLDEN_PATH = os.path.join(os.path.dirname(__file__), 'golden.json')

pytestmark = pytest.mark.golden


@pytest.fixture(scope='module')
def golden():
    if not os.path.exists(GOLDEN_PATH):
        pytest.skip(f'{GOLDEN_PATH} missing -- run tests/golden/generate_golden.py')
    with open(GOLDEN_PATH) as f:
        return json.load(f)


def _split(case_id):
    model, preset = case_id.split('::', 1)
    return model, (None if preset == '__default__' else preset)


def _load_golden():
    """Read the reference eagerly so cases can be parametrised at collection time."""
    if not os.path.exists(GOLDEN_PATH):
        return {'cases': {}, 'failures': {}, 'nondeterministic': []}
    with open(GOLDEN_PATH) as f:
        return json.load(f)


_G = _load_golden()


@pytest.mark.parametrize('case_id', sorted(_G['cases']))
def test_trajectories_unchanged(case_id, golden):
    """Every fingerprinted field still matches the reference."""
    model, preset = _split(case_id)
    got = fp.run_case(model, preset)
    deterministic = model not in set(golden.get('nondeterministic', []))
    rtol = fp.rtol_for(case_id)
    diffs = fp.compare(golden['cases'][case_id], got,
                       model_is_deterministic=deterministic, rtol=rtol)
    assert not diffs, (
        f'\ngolden drift on {case_id} at rtol={rtol:g} '
        f'({len(diffs)} field entries changed):\n'
        + '\n'.join(diffs[:40])
        + ('\n    ...' if len(diffs) > 40 else '')
        + '\n\nIf this change is intended, explain each entry in the pull request, '
          'then regenerate in a separate commit.'
    )


@pytest.mark.parametrize('case_id', sorted(_G['failures']))
def test_known_failures_still_fail(case_id, golden):
    """Cases broken at the time of the snapshot must not change silently.

    A case that starts passing is good news, but it still has to be acknowledged:
    the reference gets regenerated and the fix is recorded in the pull request.
    """
    model, preset = _split(case_id)
    expected = golden['failures'][case_id]
    with pytest.raises(Exception) as excinfo:                      # noqa: PT011
        fp.run_case(model, preset)
    got = f'{type(excinfo.value).__name__}: {excinfo.value}'
    assert got.split(':')[0] == expected.split(':')[0], (
        f'{case_id} now fails differently:\n  was: {expected[:200]}\n  now: {got[:200]}'
    )


def test_golden_is_complete(golden):
    """The reference covers every model exposed by the library."""
    models = set(fp.available_models())
    covered = {c.split('::', 1)[0] for c in list(golden['cases']) + list(golden['failures'])}
    assert models == covered, (
        f'golden does not match the model list.\n'
        f'  missing from golden: {sorted(models - covered)}\n'
        f'  stale in golden:     {sorted(covered - models)}'
    )
