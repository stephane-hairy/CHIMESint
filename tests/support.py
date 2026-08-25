"""Helpers shared by the test tree.

`tomllib` is stdlib only from Python 3.11. `pyproject.toml` declares
`requires-python = ">=3.10"`, and the CI matrix runs 3.10, so the tests that
read the project metadata cannot assume it: on 3.10 they failed with
`ModuleNotFoundError: No module named 'tomllib'` -- nine of them, invisible
until SPEC-8 ran the suite on something other than 3.11.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PYPROJECT = os.path.join(ROOT, 'pyproject.toml')


def toml_loads(text):
    """Parse TOML with whichever reader this interpreter has.

    `tomli` is the same parser `tomllib` was adopted from, and is declared in
    the dev extra for Python < 3.11.
    """
    try:
        import tomllib
    except ModuleNotFoundError:                    # Python 3.10
        import tomli as tomllib
    return tomllib.loads(text)


def load_pyproject():
    with open(PYPROJECT, encoding='utf-8') as f:
        return toml_loads(f.read())
