import numpy as np
from spindyn.lattice import neighbor_list


def test_nearest_neighbours():
    "Test if 0th spin is correct."
    L = 6
    lattice = neighbor_list(L)
    a = lattice[0,:]
    a = np.sort(a)
    b = np.array([1, (L - 1), L, (L - 1)*L, L*L, L*L*(L-1)])
    b = np.sort(b)
    assert np.allclose(a,b)

def test_we_are_neighbors():
    """Choose random neighbor j of i and check if i is also neighbor of j."""
    rng = np.random.default_rng()
    L = 6
    N = L*L*L
    TorF = []
    lattice2 = neighbor_list(L) 
    for i in range(N):
        j = rng.choice( lattice2[i,:] )
        IsNeighbor = i in lattice2[j,:]
        TorF.append(IsNeighbor)
    TorF = np.array(TorF)
    assert np.all(TorF)