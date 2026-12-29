"""Determine a single orthogonal change of spin frame for an entire action."""

import numpy as np


def change_of_basis(a, b):
    """Given two finite real actions, return S with b[g]=S a[g] S^T for all g.

    Averaging a generic test matrix over the group gives an intertwiner.
    Its polar factor is orthogonal and still intertwines both actions.
    Reject rank-deficiency and check all operations, including improper ones.
    """
    if a.shape != b.shape or a.ndim != 3:
        raise ValueError("Incompatible actions")
    d = a.shape[1]
    if np.max(abs(a - b)) < 1e-9:
        return np.eye(d)
    if np.max(abs(np.trace(a - b, axis1=1, axis2=2))) > 1e-8:
        raise ArithmeticError("Different characters on matched spatial operations")
    rng = np.random.default_rng(401)
    for i in range(8):
        Y = np.eye(d) if i == 0 else rng.standard_normal((d, d))
        A = (b @ Y @ a.transpose(0, 2, 1)).mean(axis=0)
        u, s, v = np.linalg.svd(A)
        if s[-1] < 1e-7:
            continue
        S = u @ v
        if d == 3 and np.linalg.det(S) < 0:
            S = -S
        S[np.abs(S) < 1.0e-13] = 0
        if np.max(abs(S @ a @ S.T - b)) < 1e-9:
            return S
    raise ArithmeticError("No common orthogonal change of basis was certified")
