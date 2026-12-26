"""Independent normalizer certificate. Exact cone rays, bounded isometries, Smith shifts.
No import of the project's point-system cases or its origin solver.
"""

import json
import math
from collections import Counter
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations, permutations, product
from pathlib import Path

import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_decomp

root = Path(__file__).resolve().parents[2] / "data" / "parents"
if not __debug__:
    raise RuntimeError("Assertions required")


def Z(v):
    return np.array(v, dtype=np.int64)


IDENTITY = np.eye(3, dtype=np.int64)


def key(a):
    return tuple(map(int, a.flat))


def det(a):
    r = key(a)
    if len(r) == 1:
        return r[0]
    if len(r) == 4:
        return r[0] * r[3] - r[1] * r[2]
    a, b, c, d, e, f, g, h, i = r
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def adj(t):
    if t.shape == (2, 2):
        a, b, c, d = key(t)
        w = Z([[d, -b], [-c, a]])
    else:
        a, b, c, d, e, f, g, h, i = key(t)
        w = Z(
            [
                [e * i - f * h, c * h - b * i, b * f - c * e],
                [f * g - d * i, a * i - c * g, c * d - a * f],
                [d * h - e * g, b * g - a * h, a * e - b * d],
            ]
        )
    assert np.array_equal(w @ t, det(t) * IDENTITY[: len(t), : len(t)])
    return w


def primitive(q):
    w = math.gcd(*key(q))
    assert w > 0
    return q // w


def exact_rank(M):
    return sp.Matrix(M.tolist()).rank()


def from_inputs(mode):
    assert mode in ("bulk", "film")
    return json.loads((root / (mode + ".json")).read_text())


class Parent:
    def __init__(self, item):
        self.data = item
        self.r = r = item["rank"]
        self.g = item["n"]
        self.R = R = Z(item["R"])
        self.T = T = Z(item["T"])
        self.U = U = Z(item["U"])
        self.hm = item.get("hm", "")
        self.plane = item["P"]
        self.p = len(R)
        self.where = {key(x): i for i, x in enumerate(R)}
        assert (
            len(self.where) == self.p
            and np.array_equal(IDENTITY, R[0])
            and not T[0].any()
        )
        assert all(abs(det(a)) == 1 for a in R)
        assert np.max(abs(R)) <= 8 and np.max(abs(T)) <= 24
        self.tab = Z([[self.where[key(x @ y)] for y in R] for x in R])
        tmp = T[:, None] + (R @ T.T).transpose(0, 2, 1) - T[self.tab]
        assert not (tmp % 12).any()
        self.carry = tmp // 12
        if r == 3:
            m = det(U)
            assert 1 <= m <= 4
            R0 = Z(item["conv_R"])
            T0 = Z(item["conv_T"])
            assert len(R0) == m * len(R) and len(
                set((key(v), key(t % 12)) for v, t in zip(R0, T0))
            ) == len(R0)
            got = Counter()
            for v, t in zip(R0, T0):
                a = U @ v @ adj(U)
                assert not (a % m).any()
                j = self.where[key(a // m)]
                got[j] += 1
                assert not ((U @ t - T[j]) % 12).any()
            assert got == {i: m for i in range(len(R))}
        else:
            assert not T[:, 2].any() and not R[:, :2, 2].any() and not R[:, 2, :2].any()
            assert bool(self.plane) == bool((R[:, 2, 2] == 1).all())

    def embed(self, A):
        a = IDENTITY.copy()
        a[: self.r, : self.r] = A
        return a

    def permutation(self, a):
        assert abs(det(a)) == 1 and (self.r == 2 or det(a) == 1)
        if self.r == 2:
            assert a[2, 2] == 1 and not a[:2, 2].any() and not a[2, :2].any()
        b = adj(a) * det(a)
        j = [self.where.get(key(x), -1) for x in (a @ self.R @ b)]
        if -1 in j:
            return None
        assert sorted(j) == list(range(self.p))
        return Z(j)

    def point_generators(self):
        indices = []
        seen = {0}
        for i in range(1, self.p):
            if i in seen:
                continue
            indices.append(i)
            q = list(seen)
            for j in q:
                for generator in indices:
                    a = int(self.tab[generator, j])
                    if a not in seen:
                        q.append(a)
                        seen.add(a)
        assert len(seen) == self.p
        return indices or [0]


def dimension(R):
    r = R.shape[1]
    M = []
    for i in range(r):
        for j in range(i, r):
            w = Z(np.zeros((r, r)))
            w[i, j] = w[j, i] = 1
            M.append((R.transpose(0, 2, 1) @ w @ R - w).ravel())
    return len(M) - exact_rank(Z(M).T)


def rays(G):
    # Produce primitive integral extreme rays in primitive lattice coordinates.
    # Verify all invariance and span assertions from actual point matrices.
    r = G.r
    R = G.R[:, :r, :r]
    m = dimension(R)
    if m == 1:
        ans = [primitive((R.transpose(0, 2, 1) @ R).sum(0))]
        kind = "unique_metric"
    elif r == 3:
        B = adj(G.U)
        if m == 3:
            parts = [np.diag(z) for z in IDENTITY]
            kind = "three_axes"
        elif m == 2:
            basal = (
                Z([[2, -1, 0], [-1, 2, 0], [0, 0, 0]])
                if 143 <= G.g <= 194
                else np.diag([1, 1, 0])
            )
            parts = [basal, np.diag([0, 0, 1])]
            kind = "axis_plane"
        else:
            raise ValueError((G.g, m))
        ans = [primitive(B.T @ x @ B) for x in parts]
    else:
        assert m == 2
        x = next(a for a in R if det(a) == -1)
        ans = []
        kind = "two_axes"
        for s in (1, -1):
            p = next(a for a in x.T - s * IDENTITY[:2, :2] if a.any())
            v = Z([-p[1], p[0]])
            assert np.array_equal(x.T @ v, s * v)
            ans.append(primitive(np.outer(v, v)))
    assert len(ans) == m == exact_rank(Z([u.ravel() for u in ans]))
    for q in ans:
        assert np.array_equal(q, q.T) and not (R.transpose(0, 2, 1) @ q @ R - q).any()
        # exact PSD test (all principal minors)
        assert all(
            det(q[np.ix_(ix, ix)]) >= 0
            for j in range(1, r + 1)
            for ix in combinations(range(r), j)
        )
    # Direct sum of supports: nonnegative combinations give precisely
    # the invariant positive semidefinite cone.
    assert sum(exact_rank(u) for u in ans) == r and det(sum(ans)) > 0
    return ans, kind


@lru_cache(None)
def isometries(r, metric):
    m = Z(metric).reshape(r, r)
    assert det(m) > 0 and np.max(abs(m)) < 500
    inv = adj(m)
    vectors = []
    for j in range(r):
        b = [math.isqrt(int(m[j, j]) * int(inv[i, i]) // det(m)) for i in range(r)]
        assert max(b) < 100
        vs = [
            Z(v)
            for v in product(*(range(-u, u + 1) for u in b))
            if Z(v) @ m @ Z(v) == m[j, j]
        ]
        vectors.append(vs)
    good = []

    def extend(cols):
        j = len(cols)
        if j == r:
            w = Z(cols).T
            assert np.array_equal(w.T @ m @ w, m) and abs(det(w)) == 1
            if r == 2 or det(w) == 1:
                good.append(w)
            return
        for u in vectors[j]:
            if all(v @ m @ u == m[i, j] for i, v in enumerate(cols)):
                extend(cols + [u])

    extend([])
    return good


def block2(r, B):
    if r == 2:
        a = IDENTITY.copy()
        a[:2, :2] = B
    else:
        a = IDENTITY.copy()
        a[np.ix_([0, 2], [0, 2])] = B
        a[1, 1] = det(B)
    return a


def move(G, A):
    if G.r == 2:
        return A
    k = det(G.U)
    p = G.U @ A @ adj(G.U)
    if (p % k).any():
        return None
    return p // k


def linears(G):
    r = G.r
    if r == 3 and G.g <= 2:
        assert (
            all(
                np.array_equal(a, IDENTITY) or np.array_equal(a, -IDENTITY) for a in G.R
            )
            and not G.T.any()
        )
        assert np.array_equal(G.U, IDENTITY)
        L = [IDENTITY] + [
            IDENTITY + np.outer(IDENTITY[i], IDENTITY[j])
            for i, j in permutations(range(3), 2)
        ]
        return L, "SL3", [], L[1:]
    if r == 3 and G.g <= 15:
        assert G.hm[0] in ("P", "C")
        assert G.U.tolist() == (
            IDENTITY.tolist() if G.hm[0] == "P" else [[1, 1, 0], [-1, 1, 0], [0, 0, 1]]
        )
        assert all(
            np.array_equal(a, np.diag([a[0, 0], a[1, 1], a[0, 0]]))
            for a in Z(G.data["conv_R"])
        )
        assert any(a[0, 0] != a[1, 1] for a in Z(G.data["conv_R"]))
        assert not (Z(G.data["conv_T"]) % 6).any()
        kind = "GL2_mono"
    elif r == 2 and all(
        np.array_equal(a[:2, :2], IDENTITY[:2, :2] * a[0, 0]) for a in G.R
    ):
        assert not (G.T % 6).any()
        kind = "GL2_layer"
    else:
        basis, kind = rays(G)
        A = list(isometries(r, key(sum(basis))))
        return [G.embed(v) for v in A], kind, basis, []
    # Level-two kernel: two even shears and two independent sign changes.
    K = []
    for j in (0, 1):
        b = IDENTITY[:2, :2].copy()
        b[j, 1 - j] = 2
        e = IDENTITY[:2, :2].copy()
        e[j, j] = -1
        K.extend(move(G, block2(r, h)) for h in (b, e))
    assert all(a is not None for a in K)
    Z2 = [Z(t).reshape(2, 2) for t in product([0, 1], repeat=4)]
    small = [b for b in Z2 if abs(det(b)) == 1]
    assert len(small) == 6
    lifts = [move(G, block2(r, x)) for x in small]
    return [a for a in lifts if a is not None] + K, kind, [], K


def smith(M):
    a = sp.Matrix(M.tolist())
    D, P, V = smith_normal_decomp(a, domain=sp.ZZ)
    assert P * a * V == D and abs(P.det()) == abs(V.det()) == 1
    assert D.is_diagonal()
    return (Z(x.tolist()) for x in (D, P, V, V.inv()))


class Shifts:
    def __init__(self, G):
        self.G = G
        self.r = r = G.r
        self.sel = G.point_generators()
        M = (IDENTITY - G.R[self.sel])[:, :r, :r].reshape(-1, r)
        self.D, self.P, self.V, self.Vi = smith(M)
        self.ds = tuple(map(int, np.diag(self.D)[np.diag(self.D) != 0]))
        assert min(self.ds, default=1) > 0
        self.rank = len(self.ds)
        assert not ((IDENTITY - G.R)[:, :r, :r] @ self.V[:, self.rank :]).any()
        assert max(np.max(abs(x)) for x in (self.D, self.P, self.V, self.Vi)) < 1000

    def label(self, s, den):
        return tuple(
            Q(int(t), int(den)) % 1 for t in (self.Vi @ s[: self.r])[: self.rank]
        )

    def check(self, a, perm, s, den):
        G = self.G
        assert (
            den > 0
            and np.max(abs(a)) < 1000
            and np.max(abs(s)) < 1000000
            and den < 1000000
        )
        assert not s[G.r :].any()
        base = (G.T @ a.T - G.T[perm]) * den + 12 * ((IDENTITY - G.R[perm]) @ s)
        assert not (base % (12 * den)).any()
        return base // (12 * den)

    def all(self, a, perm):
        G = self.G
        inv = np.argsort(perm)
        rhs = (G.T - G.T[inv] @ a.T)[self.sel, : self.r].ravel()
        c = self.P @ rhs
        if (c[self.rank :] % 12).any():
            return []
        den = 12 * math.lcm(*self.ds)
        ans = []
        for x in product(*(range(w) for w in self.ds)):
            y = np.zeros(self.r, np.int64)
            for i, t in enumerate(x):
                y[i] = (int(c[i]) + 12 * t) * (den // (12 * self.ds[i]))
            shift = Z([0, 0, 0])
            shift[: self.r] = (self.V @ y) % den
            carry = self.check(a, perm, shift, den)
            ans.append((a, perm, carry, shift, den))
        assert (
            len(ans)
            == len({self.label(s, d) for _, _, _, s, d in ans})
            == math.prod(self.ds)
        )
        return ans


def generators(G):
    """Lift all required linear representatives, then quotient by inner moves.

    The lifts of the identity represent all discrete origin branches. Their
    compositions with any one lift of each linear action give every other
    branch. Free directions act trivially on all sections.
    """
    matrices, _, _, required = linears(G)
    smith = Shifts(G)
    lifts = {}
    for a in matrices:
        if key(a) in lifts:
            continue
        p = G.permutation(a)
        if p is None:
            continue
        options = smith.all(a, p)
        if options:
            lifts[key(a)] = options
    assert all(key(a) in lifts for a in required)
    identity = lifts[key(IDENTITY)]
    assert all(len(v) == len(identity) for v in lifts.values())
    yield from (x for x in identity if x[3].any())
    # A point rotation with positive determinant acts by conjugation
    # through its own Seitz lift. Only coset representatives are needed.
    used = {key(q) for q in G.R if det(q) == 1}
    for label in sorted(lifts, reverse=True):
        if label in used:
            continue
        a, p, carry, s, d = lifts[label][-1]
        yield a, p, carry, s, d
        used.update(key(q @ a) for q in G.R if det(q) == 1)
    assert set(lifts) <= used
