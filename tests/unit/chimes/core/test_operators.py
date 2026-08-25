"""`Operators` against `np.einsum`, on the axis convention CHIMES uses.

SPEC-7. Every multisectoral model routes its couplings through these five
functions, and nothing checked them. They are one-liners over `np.matmul` and
`np.moveaxis`, which is exactly the kind of code where an axis slips without
changing any shape -- `transpose` and `sprod` both keep their result valid
under a wrong `moveaxis`, they just compute something else.

A CHIMES field is `(nx, nr, i, j)`: `nx` parallel systems, `nr` regions, then
the sectoral axes. A vector is a column, `(nx, nr, N, 1)`; a matrix is
`(nx, nr, N, N)`. The reference formulas are written as `einsum` over those
last two axes, so they read like the docstrings of the operators themselves.
"""
import numpy as np
import pytest

from chimes.libraries import Operators as O  # noqa: E741 -- the library's own name for it

NX, NR, N = 3, 2, 4


@pytest.fixture
def rng():
    return np.random.default_rng(20240712)


@pytest.fixture
def vectors(rng):
    return (rng.normal(size=(NX, NR, N, 1)), rng.normal(size=(NX, NR, N, 1)))


@pytest.fixture
def matrices(rng):
    return (rng.normal(size=(NX, NR, N, N)), rng.normal(size=(NX, NR, N, N)))


def test_sprod_is_the_sectoral_scalar_product(vectors):
    x, y = vectors
    got = O.sprod(x, y)
    expected = np.einsum('...ia,...ib->...ab', x, y)
    assert got.shape == (NX, NR, 1, 1)
    # `matmul` and `einsum` accumulate in different orders, so the agreement
    # is at rounding level, not bit-for-bit. Measured max here: 1.1e-16.
    assert np.max(np.abs(got - expected)) < 1e-14


def test_sprod_is_symmetric(vectors):
    x, y = vectors
    assert np.max(np.abs(O.sprod(x, y) - O.sprod(y, x))) == 0.0


def test_ssum_adds_the_sectors(vectors):
    x, _ = vectors
    got = O.ssum(x)
    expected = np.einsum('...ij->...j', x)[..., np.newaxis]
    assert got.shape == (NX, NR, 1, 1)
    assert np.max(np.abs(got - expected)) < 1e-14


def test_ssum_is_sprod_against_ones(vectors):
    x, _ = vectors
    assert np.max(np.abs(O.ssum(x) - O.sprod(x, np.ones_like(x)))) == 0.0


def test_ssum2_adds_along_the_second_sectoral_axis(matrices):
    m, _ = matrices
    got = O.ssum2(m)
    expected = np.einsum('...ij->...i', m)[..., np.newaxis]
    assert got.shape == (NX, NR, N, 1)
    assert np.max(np.abs(got - expected)) < 1e-14


def test_ssum2_uses_the_last_axis_not_the_first(rng):
    """A matrix with a single non-zero entry pins which index survives."""
    m = np.zeros((1, 1, N, N))
    m[0, 0, 1, 2] = 5.0
    got = O.ssum2(m)[0, 0, :, 0]
    assert got[1] == 5.0 and got.sum() == 5.0


def test_transpose_swaps_the_sectoral_axes(matrices):
    m, _ = matrices
    got = O.transpose(m)
    expected = np.einsum('...ij->...ji', m)
    assert np.max(np.abs(got - expected)) == 0.0
    assert np.max(np.abs(O.transpose(got) - m)) == 0.0


def test_transpose_leaves_the_parallel_and_region_axes_alone(matrices):
    """`moveaxis(-1, -2)` must not reach `nx` or `nr`."""
    m, _ = matrices
    got = O.transpose(m)
    assert got.shape == (NX, NR, N, N)
    for ix in range(NX):
        for ir in range(NR):
            assert np.array_equal(got[ix, ir], m[ix, ir].T)


def test_matmul_contracts_the_inner_sectoral_index(matrices, vectors):
    m, _ = matrices
    v, _ = vectors
    got = O.matmul(m, v)
    expected = np.einsum('...ij,...jk->...ik', m, v)
    assert got.shape == (NX, NR, N, 1)
    assert np.max(np.abs(got - expected)) < 1e-14


def test_matmul_of_matrices_matches_einsum(matrices):
    a, b = matrices
    got = O.matmul(a, b)
    expected = np.einsum('...ij,...jk->...ik', a, b)
    assert np.max(np.abs(got - expected)) < 1e-14


def test_matmul_is_not_the_elementwise_product(matrices):
    """Guards against an implementation drifting to `a * b`."""
    a, b = matrices
    assert np.max(np.abs(O.matmul(a, b) - a * b)) > 1e-3


def test_identity_is_neutral_for_matmul(matrices):
    a, _ = matrices
    eye = O.Identity(a)
    assert eye.shape == (N, N)
    assert np.max(np.abs(O.matmul(a, eye) - a)) < 1e-14


def test_sprod_matmul_and_transpose_agree_on_the_adjoint(matrices, vectors):
    """<Mx, y> == <x, M^T y>: the three operators share one axis convention."""
    m, _ = matrices
    x, y = vectors
    left = O.sprod(O.matmul(m, x), y)
    right = O.sprod(x, O.matmul(O.transpose(m), y))
    assert np.max(np.abs(left - right)) < 1e-14
