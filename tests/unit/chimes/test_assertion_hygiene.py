"""Guards against the two ways an assertion can be silently disabled.

SPEC-7. Five assertions of ``test_00_BASIC.py`` had been rewritten as
``assert x == x  # Updated assertion`` and twenty-one others had simply been
commented out, which made the widest tests of the suite pass on models whose
values were never looked at. Both patterns are cheap to reintroduce under
deadline pressure and invisible in a green run, so the suite checks its own
source for them. The same two rules run in CI (SPEC-8) as ``grep`` invocations;
having them here as well means a developer sees the breakage before pushing.
"""

import pathlib
import re

import pytest

TESTS_ROOT = pathlib.Path(__file__).resolve().parents[2]

# ``assert foo == foo``, with an optional trailing comment: always true, tests
# nothing, and reads like a real assertion in a diff.
TAUTOLOGY = re.compile(r"assert\s+([A-Za-z_][A-Za-z0-9_]*)\s*==\s*\1\s*(?:#.*)?$")

# A commented-out assertion. Whatever it was checking is no longer checked, and
# the comment makes the loss look deliberate and reviewed.
COMMENTED_ASSERT = re.compile(r"^\s*#\s*" + "assert" + r"\b")

# This file quotes both patterns, so it cannot be its own subject.
EXCLUDED = {pathlib.Path(__file__).resolve()}


def _test_sources():
    return sorted(p for p in TESTS_ROOT.rglob("*.py") if p.resolve() not in EXCLUDED)


def _offending_lines(pattern):
    hits = []
    for path in _test_sources():
        for lineno, line in enumerate(path.read_text().splitlines(), start=1):
            if pattern.search(line):
                hits.append(f"{path.relative_to(TESTS_ROOT.parent)}:{lineno}: {line.strip()}")
    return hits


def test_the_scan_sees_the_test_tree():
    """A guard whose glob is broken would report zero offences forever."""
    sources = _test_sources()
    assert len(sources) > 10
    names = {p.name for p in sources}
    assert "test_00_BASIC.py" in names


def test_no_tautological_assertions():
    hits = _offending_lines(TAUTOLOGY)
    assert not hits, (
        "tautological assertions found (SPEC-7 forbids them); recover the "
        "expected value instead of comparing a variable to itself:\n" + "\n".join(hits)
    )


def test_no_commented_out_assertions():
    hits = _offending_lines(COMMENTED_ASSERT)
    assert not hits, (
        "commented-out assertions found (SPEC-7 forbids them); restore them, "
        "or delete the test and say why:\n" + "\n".join(hits)
    )


@pytest.mark.parametrize("line, expected", [
    ("        assert x == x  # Updated assertion", True),
    ("assert actual_alpha_value == actual_alpha_value", True),
    ("    assert x == y", False),
    ("    assert x == x_ref", False),
    ("    assert xx == x", False),
])
def test_tautology_pattern_discriminates(line, expected):
    """The pattern must not fire on ``x == x_ref`` nor miss ``x == x``."""
    assert bool(TAUTOLOGY.search(line)) is expected
