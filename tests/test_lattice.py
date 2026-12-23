import numpy as np
from spindyn.lattice import neighbor_list, index_to_coor
import pytest


def test_nearest_neighbours():
    "Test if 0th spin is correct."
    L = 6
    lattice = neighbor_list(L)
    a = lattice[0, :]
    a = np.sort(a)
    b = np.array([1, (L - 1), L, (L - 1) * L, L * L, L * L * (L - 1)])
    b = np.sort(b)
    assert np.array_equal(a, b)


def test_we_are_neighbors():
    """Check if i is neighbor of j when j is neighbor of i."""
    L = 6
    N = L * L * L
    TorF = []
    lattice2 = neighbor_list(L)
    for i in range(N):
        for k in range(6):
            j = lattice2[i, k]
            IsNeighbor = i in lattice2[j, :]
            TorF.append(IsNeighbor)
    TorF = np.array(TorF)
    assert np.all(TorF)


def test_index_out_of_range_raises():
    """Test if there is 'out of range' Value Error, if index is bigger than N."""
    with pytest.raises(ValueError, match="out of range"):
        index_to_coor(np.array([0, 300]), L=6)


def test_lattice_bigger_two():
    """Test if there is 'must be bigger' Value Error, if L is smaller or equal 2."""
    with pytest.raises(ValueError, match="must be bigger"):
        neighbor_list(L=2)


def test_index_to_coor_with_few_indices():
    """Regression test if index_to_coor() takes variable amount of indices."""
    coor = index_to_coor(np.array([0, 5, 7]), L=6)
    expected = np.array([[0, 0, 0], [5, 0, 0], [1, 1, 0]])
    assert np.array_equal(coor, expected)
