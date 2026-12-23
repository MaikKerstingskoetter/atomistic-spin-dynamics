"""Simple cubic lattice LxLxL, with nearest neighbour interaction.
Create array with shape (N=L^3, 6).
"""

import numpy as np


def coor_to_index(coorX, coorY, coorZ, L):
    """Calculate spin index from three (L^3) coordinates array and return an (L^3,) array."""
    return coorX % L + (coorY % L) * L + (coorZ % L) * L * L


def index_to_coor(index, L):
    """Calculate spin coordinates from index array and return an (len(index),3) array."""
    N = L * L * L
    if np.any(index >= N) or np.any(index < 0):
        raise ValueError("index_to_coor(): spin index out of range.")
    coor = np.zeros((len(index), 3), dtype=int)
    coor[:, 2] = index // (L * L)
    diff = index - coor[:, 2] * (L * L)
    coor[:, 1] = diff // L
    coor[:, 0] = diff - coor[:, 1] * L
    return coor


def neighbor_list(L):
    """Create list with indices of nearest neighbors and return (L^3,6) array."""
    if L <= 2:
        raise ValueError("neighbor_list(): L must be bigger than 2.")
    N = L * L * L
    NeighborList = np.zeros((N, 6), dtype=int)
    index = np.arange(N)
    coor = index_to_coor(index, L)
    coorX = coor[:, 0]
    coorY = coor[:, 1]
    coorZ = coor[:, 2]
    coorXup = coorX + 1
    coorXdown = coorX - 1
    coorYup = coorY + 1
    coorYdown = coorY - 1
    coorZup = coorZ + 1
    coorZdown = coorZ - 1
    NeighborList[:, 0] = coor_to_index(coorXup, coorY, coorZ, L)
    NeighborList[:, 1] = coor_to_index(coorXdown, coorY, coorZ, L)
    NeighborList[:, 2] = coor_to_index(coorX, coorYup, coorZ, L)
    NeighborList[:, 3] = coor_to_index(coorX, coorYdown, coorZ, L)
    NeighborList[:, 4] = coor_to_index(coorX, coorY, coorZup, L)
    NeighborList[:, 5] = coor_to_index(coorX, coorY, coorZdown, L)
    return NeighborList
