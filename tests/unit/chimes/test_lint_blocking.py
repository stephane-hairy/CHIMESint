"""The blocking lint, as a test.

SPEC-8. The repository has been here before: `.github/workflows/basic_workflow.yml`
carries a "Lint with flake8" step whose two commands are both commented out, so
the step runs and reports success while checking nothing. A rule that only
lives in CI is a rule that gets commented out the first time it is
inconvenient and nobody notices.

`E9,F63,F7,F82` is the narrow selection CI blocks on: syntax errors and
undefined names. Not style -- these are the codes that mean the file cannot
run. Having them here means a developer sees the breakage before pushing, and
that the CI step and the suite cannot drift apart.
"""
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[3]
SELECT = 'E9,F63,F7,F82'


def _flake8(*targets):
    proc = subprocess.run(
        [sys.executable, '-m', 'flake8', '--count', f'--select={SELECT}',
         '--show-source', *targets],
        cwd=ROOT, capture_output=True, text=True)
    if 'No module named flake8' in proc.stderr:
        pytest.fail('flake8 is missing: install the dev extra (pip install -e ".[dev]")')
    return proc


def test_the_library_has_no_syntax_errors_or_undefined_names():
    """`flake8 chimes/ --select=E9,F63,F7,F82` must be silent.

    An undefined name is not a style opinion: the line raises `NameError` the
    first time it is reached. Every finding cleared for this to pass was a
    function that could never have run.
    """
    proc = _flake8('chimes/')
    assert proc.returncode == 0, (
        f'blocking lint failed on chimes/ ({SELECT}):\n{proc.stdout}{proc.stderr}')


def test_the_test_tree_has_no_syntax_errors_or_undefined_names():
    proc = _flake8('tests/')
    assert proc.returncode == 0, (
        f'blocking lint failed on tests/ ({SELECT}):\n{proc.stdout}{proc.stderr}')


def test_the_rule_actually_catches_an_undefined_name(tmp_path):
    """Guards the guard: a selection that matched nothing would pass forever."""
    offender = tmp_path / 'offender.py'
    offender.write_text('def f():\n    return undefined_name_xyz\n')
    proc = _flake8(str(offender))
    assert proc.returncode != 0
    assert 'F821' in proc.stdout
