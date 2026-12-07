"""Exact trajectory distances, written to match the `traj_dist` library that SIMformer used
to build the ground-truth matrices (point distance = plain Euclidean on (lon, lat) degrees).
   dtw(a, b)       sum of matched point gaps          (traj_dist 'dtw')
   frechet(a, b)   largest matched point gap          (traj_dist 'discret_frechet')
   hausdorff(a, b) farthest point from the other set  (traj_dist 'hausdorff')
a, b: float64 arrays of shape (n, 2). numba makes each call fast (~ tens of microseconds)."""
import numpy as np
from numba import njit


@njit(cache=True, fastmath=False)
def _pd(a, i, b, j):
    dx = a[i, 0] - b[j, 0]
    dy = a[i, 1] - b[j, 1]
    return np.sqrt(dx * dx + dy * dy)


@njit(cache=True)
def dtw(a, b):
    n, m = a.shape[0], b.shape[0]
    C = np.full((n + 1, m + 1), np.inf)
    C[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best = min(C[i - 1, j], C[i, j - 1], C[i - 1, j - 1])
            C[i, j] = _pd(a, i - 1, b, j - 1) + best
    return C[n, m]


@njit(cache=True)
def frechet(a, b):
    n, m = a.shape[0], b.shape[0]
    C = np.empty((n, m))
    for i in range(n):
        for j in range(m):
            d = _pd(a, i, b, j)
            if i == 0 and j == 0:
                C[i, j] = d
            elif i == 0:
                C[i, j] = max(C[i, j - 1], d)
            elif j == 0:
                C[i, j] = max(C[i - 1, j], d)
            else:
                C[i, j] = max(min(C[i - 1, j], C[i - 1, j - 1], C[i, j - 1]), d)
    return C[n - 1, m - 1]


@njit(cache=True)
def _directed_haus(a, b):
    worst = 0.0
    for i in range(a.shape[0]):
        best = np.inf
        for j in range(b.shape[0]):
            d = _pd(a, i, b, j)
            if d < best:
                best = d
        if best > worst:
            worst = best
    return worst


@njit(cache=True)
def hausdorff(a, b):
    return max(_directed_haus(a, b), _directed_haus(b, a))


DIST = {"dtw": dtw, "frechet": frechet, "haus": hausdorff}


def to_arrays(traj_list):
    """list of [[lon, lat], ...] -> list of contiguous float64 (n, 2) arrays"""
    return [np.ascontiguousarray(np.asarray(t, dtype=np.float64)[:, :2]) for t in traj_list]
