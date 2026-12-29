"""Propose ordinary finite-group character tables for previously unseen laws.

Numerical diagonalization only proposes character values. Fourier inversion on
each cyclic subgroup yields integer eigenvalue multiplicities. The caller must
then check the complete table by integral class-algebra arithmetic.
"""

import math

import numpy as np

from .characters import powers
from .portable import class_tensor


def classes(T):
    n = len(T)
    inverse = T.argmin(axis=1)
    labels = np.full(n, -1, dtype=int)
    count = 0
    for g in range(n):
        if labels[g] >= 0:
            continue
        orbit = T[T[:, g], inverse]
        labels[orbit] = count
        count += 1
    return labels, count


def cyclic_data(T, C, reps):
    periods = []
    for g in reps:
        word = [0]
        x = int(g)
        while x != 0 and len(word) <= len(T):
            word.append(int(C[x]))
            x = int(T[x, g])
        if len(T) % len(word):
            raise ArithmeticError("Invalid element order")
        periods.append(word)
    exponent = math.lcm(*map(len, periods))
    if len(T) % exponent:
        raise ArithmeticError("Invalid quotient exponent")
    return periods, exponent


def _integral(values):
    out = np.rint(values.real)
    if np.max(abs(values - out)) > 1e-6:
        raise ArithmeticError("Unresolved eigenvalue multiplicities")
    return out.astype(np.int64)


def _attempt(n, sizes, counts, sq, cycles, e, rng):
    k = len(sizes)
    # Normalized class sums form an orthonormal basis of the center.
    # A generic Hermitian central element has the primitive central
    # idempotents as eigenvectors, up to independent scale and phase.
    z = rng.standard_normal(k) + 1j * rng.standard_normal(k)
    M = (z @ counts.reshape(k, -1)).reshape(k, k).T / np.sqrt(np.outer(sizes, sizes))
    vals, V = np.linalg.eigh((M + M.conj().T) / np.sqrt(n))
    if k > 1 and np.min(np.diff(vals)) < 1e-8:
        raise ArithmeticError("Unresolved central eigenspace")
    degrees = _integral(abs(V[0]) * np.sqrt(n))
    if min(degrees) < 1 or int(degrees @ degrees) != n:
        raise ArithmeticError("Invalid degree sum")
    chi = (V / V[0]).conj().T * degrees[:, None] / np.sqrt(sizes)
    indicator = _integral(chi[:, sq] @ sizes / n)
    basis = powers(e)[0]
    X = np.empty((k, k, basis.shape[-1]), np.int64)
    for j, word in enumerate(cycles):
        m = len(word)
        mult = _integral(np.fft.fft(chi[:, word], axis=1) / m)
        if mult.min() < 0 or not np.array_equal(mult.sum(1), degrees):
            raise ArithmeticError("Invalid cyclic restriction")
        X[:, j] = mult @ basis[:: e // m]
    # Keep deterministic class and irrep orders when LAPACK changes.
    order = sorted(range(k), key=lambda i: (int(degrees[i]), tuple(X[i].ravel())))
    return indicator[order], X[order]


def propose(T):
    C, k = classes(T)
    sizes, counts, reps, _, sq = class_tensor(T, C, k)
    cycles, e = cyclic_data(T, C, reps)
    rng = np.random.default_rng(816270)
    for _ in range(6):
        try:
            fs, X = _attempt(len(T), sizes, counts, sq, cycles, e, rng)
            return e, C + 1, fs, X
        except (ArithmeticError, np.linalg.LinAlgError) as exc:
            last = exc
    raise ArithmeticError(
        f"Cannot separate the {k} classes of an order-{len(T)} quotient"
    ) from last
