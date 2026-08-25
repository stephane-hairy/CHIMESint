"""
CHIMES must be installable and usable from outside its source tree.

SPEC-5: `setup.py` did not even parse, and the model library lived *next to* the
package rather than inside it, so `pip install chimes` produced an import that
could not find a single model.
"""
import os
import subprocess
import sys
import venv
import warnings

import matplotlib
import pytest

matplotlib.use('Agg')
warnings.filterwarnings('ignore')

import chimes  # noqa: E402
from chimes._config import config, _DEFAULT_CONFIG  # noqa: E402

PKG = os.path.dirname(os.path.realpath(chimes.__file__))
ROOT = os.path.dirname(PKG)

# Config entries derived from where the package is installed. Persisting them
# pins one machine's absolute paths into the next environment.
DERIVED_PATH_KEYS = ('_PATH_HERE', '_PATH_MODELS', '_PATH_USER_HOME')


# --------------------------------------------------------------------- layout

def test_models_live_inside_the_package():
    assert os.path.isdir(os.path.join(PKG, 'models')), \
        'chimes/models/ is what makes the model library shippable'


def test_no_models_directory_left_beside_the_package():
    assert not os.path.isdir(os.path.join(ROOT, 'models')), \
        'the old out-of-package models/ must be gone, not duplicated'


def test_path_models_points_inside_the_package():
    assert config.get_current('_PATH_MODELS') == os.path.join(PKG, 'models')


def test_setup_py_is_gone():
    assert not os.path.exists(os.path.join(ROOT, 'setup.py')), \
        'setup.py did not parse; pyproject.toml replaces it'


def test_pyproject_declares_an_importable_distribution():
    import tomllib
    with open(os.path.join(ROOT, 'pyproject.toml'), 'rb') as f:
        cfg = tomllib.load(f)
    project = cfg['project']
    assert project['name'] == 'chimes', 'the package directory is chimes, lowercase'
    assert project['readme'] == 'README.md', 'setup.py read a nonexistent "README"'
    assert cfg['build-system']['build-backend']


@pytest.mark.parametrize('heavy', ['redivis', 'python-dotenv', 'ipywidgets',
                                   'itables', 'ipympl', 'dill'])
def test_heavy_dependencies_are_not_core(heavy):
    """Notebook and data-access extras must not be forced on every install."""
    import tomllib
    with open(os.path.join(ROOT, 'pyproject.toml'), 'rb') as f:
        cfg = tomllib.load(f)
    core = ' '.join(cfg['project']['dependencies']).lower()
    assert heavy.lower() not in core


def test_the_library_imports_without_the_notebook_extra():
    """A core install must not need `ipywidgets`.

    SPEC-8. `_chm_get.py` imported `ipywidgets` and `IPython.display` at
    module level, so `import chimes` failed outright on `pip install chimes`
    -- the wheel smoke test of the CI build job. Only
    `get_model_documentation` needs them, and it renders into a notebook.

    The existing wheel test could not catch this: it creates its venv with
    `system_site_packages=True`, so the parent environment's `ipywidgets`
    was visible. Here the module is blocked outright in a subprocess.
    """
    script = (
        'import sys\n'
        'class Blocker:\n'
        '    def find_spec(self, fullname, path=None, target=None):\n'
        '        if fullname.split(".")[0] == "ipywidgets":\n'
        '            raise ImportError("no notebook extra: " + fullname)\n'
        '        return None\n'
        'sys.meta_path.insert(0, Blocker())\n'
        'import matplotlib; matplotlib.use("Agg")\n'
        'import chimes as chm\n'
        'h = chm.Hub("GK", verb=False); h.run(verb=False)\n'
        'print("CORE OK", h.dfields["time"]["value"][-1, 0, 0, 0, 0])\n'
    )
    out = subprocess.run([sys.executable, '-c', script], cwd=ROOT,
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-3000:]
    assert 'CORE OK' in out.stdout


def test_model_documentation_asks_for_the_notebook_extra():
    """Blocked, it must say which extra to install, not fail on a bare name."""
    script = (
        'import sys\n'
        'class Blocker:\n'
        '    def find_spec(self, fullname, path=None, target=None):\n'
        '        if fullname.split(".")[0] == "ipywidgets":\n'
        '            raise ImportError("no notebook extra: " + fullname)\n'
        '        return None\n'
        'sys.meta_path.insert(0, Blocker())\n'
        'import matplotlib; matplotlib.use("Agg")\n'
        'import chimes as chm\n'
        'try:\n'
        '    chm.get_model_documentation("GK")\n'
        'except ImportError as err:\n'
        '    print("MESSAGE", err)\n'
    )
    out = subprocess.run([sys.executable, '-c', script], cwd=ROOT,
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-3000:]
    assert 'chimes[notebook]' in out.stdout, out.stdout


def test_dill_is_not_imported_anywhere():
    """SPEC-5: cloudpickle replaced it; the dependency is dead."""
    out = subprocess.run(
        ['grep', '-rn', '--include=*.py', '-E', r'import dill|dill\.', PKG],
        capture_output=True, text=True)
    assert out.stdout == '', out.stdout


def test_package_data_covers_every_model_file():
    """Whatever globs the build uses must match all shipped model modules."""
    import fnmatch
    import tomllib
    with open(os.path.join(ROOT, 'pyproject.toml'), 'rb') as f:
        cfg = tomllib.load(f)
    patterns = cfg['tool']['setuptools']['package-data']['chimes']
    missed = []
    for dirpath, _, filenames in os.walk(os.path.join(PKG, 'models')):
        for name in filenames:
            if not name.endswith('.py'):
                continue
            rel = os.path.relpath(os.path.join(dirpath, name), PKG)
            if not any(fnmatch.fnmatch(rel, p) for p in patterns):
                missed.append(rel)
    assert not missed, f'{len(missed)} model files not covered, e.g. {missed[:3]}'


def test_no_windows_separators_in_package_paths():
    """`__init__` built paths with hard-coded backslashes."""
    src = open(os.path.join(PKG, '__init__.py')).read()
    offenders = [line.strip() for line in src.splitlines()
                 if '\\_' in line or '\\doc' in line]
    assert not offenders, offenders


# --------------------------------------------------------------- config paths

@pytest.mark.parametrize('key', DERIVED_PATH_KEYS)
def test_derived_paths_are_not_persisted(key, tmp_path):
    """A config file written on one machine must not pin paths on the next."""
    assert key in _DEFAULT_CONFIG
    assert not config._is_persisted(key), \
        f'{key} is derived from the install location and must not be saved'


def test_stale_persisted_paths_are_ignored_on_load():
    """Loading a config that pins an old absolute path must not win."""
    stale = {'_PATH_MODELS': '/nonexistent/old/checkout/models', '_SOLVER': 'rk1'}
    merged = config._merge_user_config(
        {k: dict(v) for k, v in _DEFAULT_CONFIG.items()}, stale)
    assert merged['_PATH_MODELS']['current'] == os.path.join(PKG, 'models')
    assert merged['_SOLVER']['current'] == 'rk1', 'non-path settings still apply'


def test_private_model_folder_still_works(tmp_path):
    """SPEC-5 risk: user models living outside the package must keep loading."""
    folder = tmp_path / 'mymodels'
    folder.mkdir()
    (folder / '_model_SPEC5Local.py').write_text(
        '''"""A user model living outside the installed package."""
_DESCRIPTION = "local test model"
_LOGICS = {"differential": {"u": {"func": lambda u: -u, "initial": 1.0}}}
_SUPPLEMENTS = {}
_PRESETS = {}
''')
    previous = config.get_current('_LOCAL_MODEL')
    config._config_data['_LOCAL_MODEL']['current'] = str(folder)
    try:
        hub = chimes.Hub('SPEC5Local', verb=False)
        hub.run(verb=False)
    finally:
        config._config_data['_LOCAL_MODEL']['current'] = previous


# ------------------------------------------------------------------ the build

@pytest.mark.packaging
def test_suite_runs_from_another_directory(tmp_path):
    """SPEC-5 acceptance: the suite must not depend on the current directory.

    `tests/golden/test_golden.py` imports `tests.golden._fingerprint`, which used
    to resolve only because `python -m pytest` puts the current directory on the
    path. The root `conftest.py` makes that explicit.
    """
    out = subprocess.run(
        [sys.executable, '-m', 'pytest', os.path.join(ROOT, 'tests'),
         '-q', '-m', 'not golden and not packaging',
         '-k', 'solver_order or field_sizes', '--no-header'],
        cwd=str(tmp_path), capture_output=True, text=True,
        env={**os.environ, 'MPLBACKEND': 'Agg'})
    assert out.returncode == 0, (out.stdout + out.stderr)[-3000:]


@pytest.mark.packaging
def _venv_python(env_dir):
    """Interpreter inside a freshly created venv.

    `venv` lays out `bin/python` on POSIX and `Scripts\\python.exe` on Windows.
    Hard-coding the POSIX form made this test fail with
    `FileNotFoundError: [WinError 2]` on the three Windows cells of the CI
    matrix -- invisible until SPEC-8 ran the suite on something other than
    ubuntu.
    """
    if os.name == 'nt':
        return env_dir / 'Scripts' / 'python.exe'
    return env_dir / 'bin' / 'python'


def test_wheel_installs_and_runs_from_another_directory(tmp_path):
    """The acceptance criterion itself: build, install elsewhere, run a model."""
    pytest.importorskip('build')
    dist = tmp_path / 'dist'
    subprocess.run([sys.executable, '-m', 'build', '--wheel', '--no-isolation',
                    '--outdir', str(dist), ROOT], check=True, capture_output=True)
    wheels = list(dist.glob('chimes-*.whl'))
    assert len(wheels) == 1, [p.name for p in dist.iterdir()]

    env_dir = tmp_path / 'venv'
    venv.create(env_dir, with_pip=True, system_site_packages=True)
    py = _venv_python(env_dir)
    subprocess.run([str(py), '-m', 'pip', 'install', '--no-deps', '--no-index',
                    str(wheels[0])], check=True, capture_output=True)

    script = (
        'import matplotlib; matplotlib.use("Agg")\n'
        'import chimes as chm\n'
        'names = sorted(chm.get_available_models(Return=True)'
        '["Short Documentation"].keys())\n'
        'h = chm.Hub("GK", verb=False); h.run(verb=False)\n'
        'print("MODELS", len(names))\n'
    )
    out = subprocess.run([str(py), '-c', script], cwd=str(tmp_path),
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-3000:]
    assert 'MODELS 26' in out.stdout, out.stdout[-2000:]
