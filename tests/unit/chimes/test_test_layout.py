"""
The test tree must not put its own directories on `sys.path`.

`tests/unit/chimes/` mirrors the name of the library. Four `__init__.py` files in
the tree each inserted a hand-computed relative path meant to reach the
repository root; two of them missed. `tests/unit/chimes/integration/__init__.py`
inserted `tests/unit`, which makes `import chimes` resolve to the *test* package
-- so running a single test module died on `ModuleNotFoundError: No module named
'chimes._config'`, while the full run happened to work because an earlier module
had already imported the real library. `tests/unit/chimes/plots/__init__.py`
inserted the parent directory of the repository.

The root `conftest.py` (SPEC-5) is the single place that puts the repository on
the path.
"""
import os
import pathlib
import re
import subprocess
import sys
import warnings

import matplotlib
import pytest

matplotlib.use('Agg')
warnings.filterwarnings('ignore')

import chimes  # noqa: E402

ROOT = pathlib.Path(chimes.__file__).resolve().parent.parent
TESTS = ROOT / 'tests'

INITS = sorted(TESTS.rglob('__init__.py'))


def test_there_are_init_files_to_check():
    assert INITS, 'precondition: the test tree is a package tree'


@pytest.mark.parametrize('init', INITS, ids=lambda p: str(p.relative_to(TESTS)))
def test_no_sys_path_surgery_in_test_packages(init):
    body = init.read_text()
    assert not re.search(r'sys\.path\.(insert|append)', body), (
        f'{init.relative_to(ROOT)} edits sys.path; the root conftest.py does that')


def test_chimes_resolves_to_the_library_not_the_test_package():
    assert pathlib.Path(chimes.__file__).resolve().parent == (ROOT / 'chimes'), \
        f'imported {chimes.__file__} instead of the library'


def test_a_single_test_module_can_be_run_on_its_own():
    """The symptom: `pytest tests/unit/chimes/integration/test_00_BASIC.py` failed."""
    target = TESTS / 'unit' / 'chimes' / 'integration' / 'test_00_BASIC.py'
    out = subprocess.run(
        [sys.executable, '-m', 'pytest', str(target), '-q', '--collect-only', '--no-header'],
        cwd=str(ROOT), capture_output=True, text=True,
        env={**os.environ, 'MPLBACKEND': 'Agg'})
    assert out.returncode == 0, (out.stdout + out.stderr)[-2500:]
