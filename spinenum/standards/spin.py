"""Spinor section adapted from the release spin-lift builder."""

import numpy as np
from scipy.spatial.transform import Rotation


def spinors(U):
    anti = np.linalg.det(U) < 0
    Q = Rotation.from_matrix(U * (1 - 2 * anti)[:, None, None]).as_quat()
    first = np.roll(Q, 1, axis=1)
    lead = first[np.arange(len(Q)), np.argmax(abs(first) > 1e-8, axis=1)]
    x, y, z, w = (Q * np.sign(lead)[:, None]).T
    SU = np.array([[w - 1j * z, -y - 1j * x], [y - 1j * x, w + 1j * z]]).transpose(
        2, 0, 1
    )
    SU[anti] = SU[anti] @ np.array([[0, 1], [-1, 0]])
    return anti, SU
