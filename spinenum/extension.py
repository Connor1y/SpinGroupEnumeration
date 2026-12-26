"""Exact spin-plane extension for any commensurate translation index n > 8.

A faithful abelian subgroup of O(d), d <= 3, of order > 8 cannot consist
only of real signs. Its non-real pair determines a unique plane. The
remaining line (if present) transforms by a sign. All calculations used
to classify actions, including nonsymmorphic phases, are integral.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import math
from typing import NamedTuple

import numpy as np
import sympy as sp
from sympy.matrices.normalforms import hermite_normal_form

from .axial.compare import sections
from .operations import integral
from .periodic.affine import Parent, from_inputs, generators, smith
from .sweep import FAMILIES, axial_inputs
from .wyckoff import axial_parents, plane_parents


def ints(x):
    return tuple(map(int, x))


class Action(NamedTuple):
    k: tuple  # planar character on parent primitive translations, in turns / n
    eps: tuple  # orientation of the plane under each parent point section
    angle: tuple  # angular parts of that section, in turns / (n |P|)
    ell: tuple  # empty for d=2, otherwise the line character, in half turns
    sign: tuple  # parity of the line on the same section


@dataclass(eq=False)
class Spatial:
    family: str
    parent: int
    axes: tuple
    R: np.ndarray
    t12: np.ndarray
    table: np.ndarray
    carry: np.ndarray
    rotations: np.ndarray
    normalizer: tuple

    @property
    def order(self):
        return len(self.R)

    @property
    def scalar(self):
        # For scalar symmorphic actions in rank >= 2, all SL(r,Z)
        # transformations lift with zero carry. Reduce these orbits directly.
        r = len(self.axes)
        return (
            r >= 2
            and not self.t12.any()
            and np.array_equal(
                self.rotations, self.rotations[:, 0, 0, None, None] * np.eye(r)
            )
        )


@lru_cache(96)
def spatial(f, g):
    D, r, _ = FAMILIES[f]
    if r == 1:
        rod = axial_parents()[f, g]
        G = axial_inputs()[0][rod]
        R, t, axes = sections(G, f[1])
        moves = [
            (np.array([[s]]), np.argsort(p), c[:, None]) for s, _, _, p, c in G.aut
        ]
        return Spatial(
            f,
            g,
            tuple(axes),
            R,
            t,
            G.tab,
            G.carry[:, :, None],
            G.s[:, None, None],
            tuple(moves),
        )
    item = from_inputs("bulk")[g - 1] if r == 3 else plane_parents()[f, g]
    G = Parent(item)
    moves = [
        (integral(np.linalg.inv(a[:r, :r])), np.argsort(p), c[:, :r])
        for a, p, c, _, _ in generators(G)
    ]
    return Spatial(
        f,
        g,
        tuple(range(r)),
        G.R[:, :D, :D],
        G.T[:, :D],
        G.tab,
        G.carry[:, :, :r],
        G.R[:, :r, :r],
        tuple(moves),
    )


def words(T, positive=None):
    """Greedy generators and a left product tree, possibly for a subgroup."""
    p = len(T)
    if positive is None:
        positive = range(p)
    gs = []
    tree = []
    seen = {0}
    for i in positive:
        if i in seen:
            continue
        gs.append(int(i))
        todo = list(sorted(seen))
        for b in todo:
            for a in gs:
                out = int(T[a, b])
                if out not in seen:
                    seen.add(out)
                    todo.append(out)
                    tree.append((out, a, b))
    assert seen == set(positive)
    return gs, tree


def line_characters(G, gs, tree):
    """All homomorphisms of the space group to the real signs."""
    r = len(G.axes)
    for e in product((0, 1), repeat=r):
        v = np.array(e)
        if ((v @ G.rotations - v) % 2).any():
            continue
        c = G.carry @ v
        for bits in product((0, 1), repeat=len(gs)):
            b = np.zeros(G.order, dtype=int)
            b[gs] = bits
            for out, i, j in tree:
                if out not in gs:
                    b[out] = (b[i] + b[j] - c[i, j]) % 2
            if not ((b[:, None] + b - b[G.table] - c) % 2).any():
                yield e, ints(b)


@lru_cache(8192)
def null_parameters(r, a):
    A = np.array(a, dtype=int).reshape(-1, r)
    if not A.any():
        return (0,) * r, np.eye(r, dtype=int)
    D, _, V, _ = smith(A)
    return tuple(abs(int(D[j, j])) for j in range(r)), V


def covectors(G, n, eps, gs):
    """All plane weights satisfying k R_i = eps_i k in Z/n, up to k -> -k."""
    r = len(G.axes)
    if G.scalar:
        if np.array_equal(G.rotations[:, 0, 0], eps):
            for h in (1, 2) if n % 2 == 0 else (1,):
                yield (0,) * (r - 1) + (h,)
        return
    a = G.rotations[gs].transpose(0, 2, 1) - np.array(eps)[gs, None, None] * np.eye(
        r, dtype=int
    )
    divisors, V = null_parameters(r, ints(a.ravel()))
    parameters = [range(0, n, n // math.gcd(n, d)) for d in divisors]
    for vec in product(*parameters):
        if math.gcd(n, *vec) > 2:
            continue
        k = ints((V @ vec) % n)
        if k < tuple((-v) % n for v in k):
            yield k


def phase_plan(G, eps):
    """Solve on the positive subgroup and fix the first reflection at zero."""
    T = G.table
    plus = [j for j, a in enumerate(eps) if a == 1]
    base, tree = words(T, plus)
    orders = []
    shifts = []
    for g in base:
        s = np.zeros(len(G.axes), int)
        i = 0
        for order in range(1, G.order + 1):
            s += G.carry[g, i]
            i = int(T[g, i])
            if i == 0:
                break
        assert i == 0 and G.order % order == 0
        orders.append(order)
        shifts.append(s)
    if -1 in eps:
        a = eps.index(-1)
        tree.extend((int(T[a, b]), a, b) for b in plus)
    return base, tree, orders, shifts


def phases(G, n, k, eps, plan):
    # A(g)A(j) = T(c_gj)A(gj). On the plane, a translation
    # adds k.c/n and a reflection conjugates the following phase.
    gs, tree, orders, shifts = plan
    p = G.order
    den = p * n
    carry = (G.carry @ k) * p
    e = np.array(eps)
    choices = [
        [(int(s @ k) + n * i) * (p // m) % den for i in range(m)]
        for s, m in zip(shifts, orders, strict=True)
    ]
    for vals in product(*choices):
        a = np.zeros(p, dtype=np.int64)
        a[gs] = vals
        for out, i, j in tree:
            if out not in gs:
                a[out] = (a[i] + eps[i] * a[j] - carry[i, j]) % den
        if not ((a[:, None] + e[:, None] * a - a[G.table] - carry) % den).any():
            yield ints(a)


def jordan(n, r):
    """Number of primitive r-tuples modulo n."""
    a = n**r
    for q in sp.factorint(n):
        a -= a // (int(q) ** r)
    return a


def candidates(G, n):
    gs, tree = words(G.table)
    lines = list(line_characters(G, gs, tree))
    orders = {n: jordan(n, len(G.axes)) // 2}
    if n % 2 == 0:
        orders[n // 2] = jordan(n // 2, len(G.axes)) // 2
    for ell, bits in lines:
        if any(ell):
            continue
        eps = tuple(1 - 2 * s for s in bits)
        plan = phase_plan(G, eps)
        for k in covectors(G, n, eps, gs):
            h = math.gcd(n, *k)
            m = n // h
            assert h in (1, 2) and m > 2
            within = {(0,) * len(k)}
            if m % 2 == 0:
                within.add(tuple((x // h) % 2 for x in k))
            for angle in phases(G, n, k, eps, plan):
                count = orders[m] if G.scalar else 1
                if h == 1:
                    yield Action(k, eps, angle, (), ()), count
                for line, parity in lines:
                    if (line in within) != (h == 1):
                        continue
                    if G.scalar and h == 2:
                        if line != (1,) + (0,) * (len(k) - 1):
                            continue
                        mult = 2 ** len(k) - len(within)
                    else:
                        mult = 1
                    yield Action(k, eps, angle, line, parity), count * mult


def normalize(n, k, eps, angle, ell, sign):
    """Quotient a common rotation and a reflection of the entire spin plane."""
    p = len(eps)
    k = ints(np.asarray(k) % n)
    inverse = tuple((-v) % n for v in k)
    eps = ints(eps)
    a = np.asarray(angle)
    if -1 in eps:
        a = a - (np.array(eps) == -1) * a[eps.index(-1)]
    if inverse < k:
        k = inverse
        a = -a
    return Action(
        k, eps, ints(a % (n * p)), ints(ell), ints(np.asarray(sign, dtype=int) % 2)
    )


def move(G, n, s, op):
    """Push the entire action along one affine normalizer, including its carry."""
    inv, back, carry = op
    if G.scalar and not np.array_equal(inv, np.eye(len(s.k))):
        return s
    k = (s.k @ inv) % n
    ang = (np.asarray(s.angle) - (carry @ k) * G.order)[back]
    eps = np.array(s.eps)[back]
    if s.ell:
        ell = (s.ell @ inv) % 2
        b = (np.asarray(s.sign) - carry @ ell)[back]
    else:
        ell = b = ()
    return normalize(n, k, eps, ang, ell, b)


def components(G, n, *, include_members=False):
    """Return the representatives and exact orbit sizes for one parent/index."""
    if n <= 8:
        raise ValueError("The spin-plane reduction requires ik > 8")
    if n > np.iinfo(np.int64).max // (1000 * G.order):
        raise OverflowError(
            "Use an arbitrary-precision coordinate backend for this index"
        )
    remaining = dict(candidates(G, n))
    ordered = sorted(remaining)
    for state in ordered:
        if state not in remaining:
            continue
        members = [state]
        seen = {state}
        size = remaining.pop(state)
        for s in members:
            for op in G.normalizer:
                t = move(G, n, s, op)
                if t in remaining:
                    size += remaining.pop(t)
                    members.append(t)
                    seen.add(t)
                elif t not in seen:
                    raise ArithmeticError(
                        "A normalizer image is absent from its affine orbit"
                    )
        yield state, size, (tuple(members) if include_members else ())


@lru_cache(4096)
def magnetic_lattice(n, k, ell):
    """Column HNF of ker(k mod n) intersected with ker(ell mod 2)."""
    r = len(k)
    basis = np.eye(r, dtype=int)
    for row, den in ((k, n), (ell, 2)):
        if not any(row):
            continue
        a = (row @ basis) % den
        if not a.any():
            continue
        D, _, V, _ = smith(a[None])
        V[:, 0] *= den // math.gcd(den, int(D[0, 0]))
        basis = np.array(
            hermite_normal_form(sp.Matrix((basis @ V).tolist())).tolist(),
            dtype=np.int64,
        )
    if (
        math.prod(map(int, basis.diagonal())) != n
        or ((k @ basis) % n).any()
        or (ell and ((ell @ basis) % 2).any())
    ):
        raise ArithmeticError("The spin translation kernel has the wrong index")
    basis.flags.writeable = False
    return basis


class Law:
    """Finite Seitz products, evaluated only at requested indices."""

    def __init__(self, G, H, n):
        self.G, self.H, self.n = G, H, n
        self.lifts = np.array(
            list(product(*(range(int(j)) for j in H.diagonal()))), int
        )
        assert len(self.lifts) == n

    def __len__(self):
        return self.n * self.G.order

    def residue(self, v):
        """Column reduction in H. No coordinates outside the periodic subspace."""
        s = np.array(v, dtype=int, copy=True)
        linear = 0
        stride = 1
        for j in reversed(range(len(self.H))):
            m = self.H[j, j]
            s -= (s[..., j] // m)[..., None] * self.H[:, j]
            linear += stride * s[..., j]
            stride *= m
        return linear

    def __getitem__(self, key):
        a, b = key
        i, x = np.asarray(a) // self.n, np.asarray(a) % self.n
        j, y = np.asarray(b) // self.n, np.asarray(b) % self.n
        shift = (
            self.G.carry[i, j]
            + self.lifts[x]
            + (self.G.rotations[i] @ self.lifts[y, ..., None])[..., 0]
        )
        return self.n * self.G.table[i, j] + self.residue(shift)


def action_matrices(G, n, law, state):
    """Evaluate the integer turn data only after the exact orbit computation."""
    k, eps, angle, ell, sign = state
    p = G.order
    d = 3 if ell else 2
    a = ((p * (law.lifts @ k)[None, :] + np.array(angle)[:, None]) % (n * p)).ravel()
    orientation = np.repeat(eps, n)
    ker = (a == 0) & (orientation == 1)
    theta = a * (2 * np.pi / (n * p))
    c, s = np.cos(theta), np.sin(theta)
    u = np.zeros((len(law), d, d))
    u[:, 0, 0] = c
    u[:, 0, 1] = -orientation * s
    u[:, 1, 0] = s
    u[:, 1, 1] = orientation * c
    if ell:
        parity = ((law.lifts @ ell)[None, :] + np.asarray(sign)[:, None]).ravel() % 2
        u[:, 2, 2] = 1 - 2 * parity
        ker &= parity == 0
    u[abs(u) < 1e-13] = 0.0
    kernel = np.flatnonzero(ker)
    if not len(kernel) or p % len(kernel) or np.any(ker[1:n]):
        raise ArithmeticError("Invalid kernel for a translation-faithful action")
    return u, kernel, p // len(kernel)


def generate(f, parent, n):
    from .api import SpinGroup
    from .operations import Operations, spatial_section

    for g in [parent] if parent else range(1, FAMILIES[f][2] + 1):
        G = spatial(f, g)
        raw = dict(R=G.R, t12=G.t12, periodic_axes=list(G.axes))
        for j, (s, size, _) in enumerate(components(G, n), 1):
            H = magnetic_lattice(n, s.k, s.ell)
            law = Law(G, H, n)
            H, R, t = spatial_section(raw, law)
            u, kernel, it = action_matrices(G, n, law, s)
            if f == "SPLG":
                rr = np.tile(np.eye(3, dtype=int), (len(R), 1, 1))
                rr[:, :2, :2] = R
                R, t = rr, np.pad(t, ((0, 0), (0, 1)))
            D = R.shape[-1]
            ops = Operations.from_action(R, t, u, law, G.axes)
            yield SpinGroup(
                f,
                g,
                n,
                it,
                u.shape[-1],
                j,
                None,
                None,
                size,
                kernel,
                H,
                np.eye(D, dtype=int),
                np.zeros(D),
                np.eye(3),
                ops,
                None,
                extension=s,
            )
