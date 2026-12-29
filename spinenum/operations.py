"""Pair the exact spatial quotient with its orthogonal action on the ordered span."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .core.realize import spin_representatives
from .standards.spin import spinors

# A finite electronic section of the pure spin kernel. The collinear case
# also has a continuous O(2) stabilizer which this section does not enumerate.
PURE = {
    1: np.array(
        [np.eye(3), np.diag([1, -1, 1]), np.diag([-1, -1, 1]), np.diag([-1, 1, 1])]
    ),
    2: np.array([np.eye(3), np.diag([1, 1, -1])]),
    3: np.eye(3)[None],
}


def integral(a):
    b = np.rint(a)
    if not np.isfinite(a).all() or np.max(abs(a - b)) > 1e-8:
        raise ArithmeticError("Expected an integral magnetic-lattice map")
    return b.astype(np.int64)


def spatial_section(spatial, block):
    """One representative for each G0/Tm element, in the H primitive basis.

    The affine lifts in the parent are not reduced. Only *after* conversion
    into magnetic coordinates can a periodic component be reduced mod one.
    """
    axes = spatial["periodic_axes"]
    rotations = np.asarray(spatial["R"], dtype=int)
    D = rotations.shape[-1]
    H = np.eye(D, dtype=int)
    H[np.ix_(axes, axes)] = block.H
    n = len(block.lifts)
    adj = integral(np.linalg.inv(H) * n)
    rn = adj @ rotations @ H
    if (rn % n).any():
        raise ArithmeticError("The lattice is not invariant")
    lifts = np.zeros((n, D), int)
    lifts[:, axes] = block.lifts
    t12 = np.asarray(spatial["t12"], dtype=np.int64)
    v = (t12[:, None] + 12 * lifts).reshape(-1, D) @ adj.T
    v[:, axes] %= 12 * n
    return H, np.repeat(rn // n, n, axis=0), v / (12 * n)


def transport(section, A, shift, *, layer=False):
    """Change magnetic coordinates by y = A x + shift (columns).

    The bulk ACC convention preserves the chosen Seitz lift. The layer
    convention chooses a new representative in the two periodic directions.
    """
    H, R, t = section
    A = np.asarray(A, int)
    B = integral(np.linalg.inv(A))
    if not np.array_equal(A @ B, np.eye(len(A))):
        raise ArithmeticError("Invalid setting change")
    shift = np.asarray(shift, float)
    R = A @ R @ B
    v = t @ A.T + shift - R @ shift
    if layer:
        den = 12 * int(round(abs(np.linalg.det(H))))
        v = integral(v * den)
        v[:, :2] %= den
        v = v / den
    return R, v


def lift_action(u, spin_basis=None):
    """Lift O(d) to the catalogue's finite 3D spin section in a common frame."""
    d = u.shape[-1]
    base = spin_representatives(u)[0]
    if spin_basis is not None:
        S = np.asarray(spin_basis, dtype=float)
        base = S @ base @ S.T
        base[abs(base) < 1e-13] = 0.0
    return (PURE[d][:, None] @ base).reshape(-1, 3, 3)


@dataclass(frozen=True, eq=False)
class Operations:
    """Operation j sends position r to R[j] r + t[j] and spin s to U[j] s.

    The first section_size elements represent G0/Tm. The remaining blocks
    multiply these by pure spin operations. All indices are zero-based.
    """

    R: np.ndarray
    t: np.ndarray
    U: np.ndarray
    anti: np.ndarray
    law: np.ndarray
    periodic_axes: tuple[int, ...]
    spin_dimension: int

    def __len__(self):
        return len(self.R)

    @property
    def section_size(self):
        return len(self.law)

    @cached_property
    def spinor(self):
        a, S = spinors(self.U)
        if not np.array_equal(a, self.anti):
            raise ArithmeticError("Inconsistent antiunitary section")
        return S

    def products(self, left, right):
        """Product indices, with NumPy broadcasting, without materializing a large table."""
        n = len(self.law)
        i, j = np.asarray(left), np.asarray(right)
        return self.law[i % n, j % n] + n * ((i // n) ^ (j // n))

    @property
    def product(self):
        j = np.arange(len(self))
        return self.products(j[:, None], j)

    @classmethod
    def from_action(cls, R, t, u, law, axes, spin_basis=None):
        d = u.shape[-1]
        U = lift_action(u, spin_basis)
        m = len(PURE[d])
        if len(R) != len(law) or len(t) != len(law) or len(U) != len(law) * m:
            raise ArithmeticError("The spin and spatial sections do not match")
        return cls(
            np.tile(R, (m, 1, 1)),
            np.tile(t, (m, 1)),
            U,
            np.linalg.det(U) < 0,
            law,
            tuple(axes),
            d,
        )
