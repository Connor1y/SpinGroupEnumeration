"""Exact rank-one Seitz sections. Space column vectors; only z has a period.
A planar map is a rotation through 30*a degrees followed on its right by
diag(1,b). e is the sign on the period and t is its translation in twelfths.
"""

import ast
import csv
import json
import re
import unicodedata
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product
from pathlib import Path

import numpy as np

src = Path(__file__).resolve().parents[2] / "data" / "parents" / "axial"


def Z(x):
    return np.array(x, dtype=np.int64)


IDENTITY = np.eye(3, dtype=np.int64)
if not __debug__:
    raise RuntimeError("Run with assertions enabled")
E = (0, 1, 1)


def key(x):
    return tuple(map(int, x.ravel()))


def mul(v, w):
    a, b, e = v
    c, d, f = w
    return ((a + b * c) % 12, b * d, e * f)


def plane_code(R, hexagonal):
    assert (
        R.shape == (3, 3)
        and not R[:2, 2].any()
        and not R[2, :2].any()
        and abs(R[2, 2]) == 1
    )
    A = R[:2, :2]
    r = Z([[1, -1], [1, 0]]) if hexagonal else Z([[0, -1], [1, 0]])
    b = Z([[1, -1], [0, -1]]) if hexagonal else Z([[1, 0], [0, -1]])
    for i in range(6 if hexagonal else 4):
        P = np.linalg.matrix_power(r, i)
        for j, B in [(1, P), (-1, P @ b)]:
            if np.array_equal(A, B):
                return (i * (2 if hexagonal else 3), j, int(R[2, 2]))
    raise ValueError((R, hexagonal))


def code_to_R(op, hexagonal):
    a, b, e = op
    unit = 2 if hexagonal else 3
    assert a % unit == 0
    r = Z([[1, -1], [1, 0]]) if hexagonal else Z([[0, -1], [1, 0]])
    j = Z([[1, -1], [0, -1]]) if hexagonal else Z([[1, 0], [0, -1]])
    B = np.linalg.matrix_power(r, a // unit)
    mat = IDENTITY.copy()
    mat[:2, :2] = B if b == 1 else B @ j
    mat[2, 2] = e
    return mat


def parse_cr(dim):
    spec = (src / "rot.jl").read_text()
    r = [None] + [
        Z([[int(t) for t in row.split()] for row in x.split(";")])
        for x in re.findall(
            r"SqSMatrix\{" + str(dim) + r",Float64\}\(\[([0-9\-; ]+)\]\)", spec
        )
    ]
    t = [None] + [
        [Q(y.strip()) for y in x.split(",")]
        for x in re.findall(r"SVector\{" + str(dim) + r",Float64\}\(([^)]+)\)", spec)
    ]

    def load(k):
        txt = (
            (src / (k + ".jl")).read_text().split(f"({dim}, 1) =>")[-1].split("\n]")[0]
        )
        return {
            int(n): ast.literal_eval(v)
            for n, v in re.findall(r"#=(\d+)=#\s*(\[[^\]]*\])", txt)
        }

    gen = load("gen")
    group = load("group")
    mode = "ROD" if dim == 3 else "FRIEZE"
    symbols = (
        (src / "sym.jl")
        .read_text()
        .split("const " + mode + "GROUP_IUCs")[1]
        .split("\n\n")[0]
    )
    labels = {
        int(n): s.replace("𝓅", "p")
        for n, s in re.findall(r'#=(\d+)=#\s*"([^"]+)"', symbols)
    }
    assert set(labels) == set(gen) == set(group) == set(range(1, 76 if dim == 3 else 8))
    if dim == 3:
        # The two input tables have distinct typographic issues. 7 has all
        # three positions, and 75 includes a 6_3 screw, tested below.
        std = json.loads((src / "pyxtal-symbols.json").read_text())
        assert [
            (i, hm, lab)
            for (i, hm), lab in zip(labels.items(), std, strict=True)
            if unicodedata.normalize("NFKC", hm) != lab
        ] == [(7, "p2/c1", "p2/c11"), (75, "p6₃/mmc", "p6/mmc")]
        labels[7] = "p2/c11"
    for i, hm in labels.items():

        def op(j, translation_id):
            if dim == 3:
                A = r[j]
                p = t[translation_id][-1] * 12
                assert not any(t[translation_id][:2])
            else:
                # For comparison embed frieze x into rod z and frieze y into rod x.
                A = IDENTITY.copy()
                A[np.ix_([2, 0], [2, 0])] = r[j]
                assert t[translation_id][1] == 0
                p = t[translation_id][0] * 12
            assert p.denominator == 1 and 0 <= p < 12
            return (*plane_code(A, dim == 3 and i >= 42), int(p))

        ops = [op(1, 1)] + [op(*x) for x in group[i]]
        gs = [op(*x) for x in gen[i]]
        assert len(ops) == len(set(ops))
        have = {ops[0]}
        todo = list(have)
        for x in todo:
            for y in gs:
                z = (*mul(y[:3], x[:3]), (y[3] + y[2] * x[3]) % 12)
                if z not in have:
                    have.add(z)
                    todo.append(z)
        assert have == set(ops), (dim, i, have, set(ops))
        yield i, hm, ops, [ops.index(x) for x in gs if x != ops[0]]


def parse_py():
    with open(src / "pyxtal-rod.csv", encoding="utf-8") as f:
        rows = list(csv.reader(f))[2:]

    def coord(v):
        v = v.replace(" ", "").replace("-", "+-")
        x = [0, 0, 0]
        y = Q(0)
        for w in v.split("+"):
            if not w:
                continue
            if w.lstrip("-") in ["x", "y", "z"]:
                x["xyz".index(w[-1])] += -1 if w.startswith("-") else 1
            else:
                y += Q(w)
        return x, y

    for g, s in rows:
        i = int(g)
        general_positions = ast.literal_eval(s)[0]
        ops = []
        for op in general_positions:
            R, T = zip(*(coord(x) for x in op.split(",")))
            assert T[:2] == (0, 0) and (12 * T[2]).denominator == 1
            ops.append((*plane_code(Z(R), i >= 42), int(12 * T[2]) % 12))
        yield i, ops


class Parent:
    def __init__(self, num, label, ops, gens):
        self.num = num
        self.label = label
        self.hex = num >= 42
        self.op = list(ops)
        self.gs = gens
        self.point = P = [x[:3] for x in ops]
        self.where = where = {x: i for i, x in enumerate(P)}
        self.p = len(P)
        assert P[0] == E and len(where) == self.p and self.op[0][3] == 0
        self.t = t = Z([x[-1] for x in ops])
        self.s = s = Z([x[2] for x in P])
        self.R = Z([code_to_R(x, self.hex) for x in P])
        self.tab = u = Z([[where[mul(v, w)] for w in P] for v in P])
        self.carry = c = t[:, None] + s[:, None] * t[None, :] - t[u]
        assert not (c % 12).any() and np.array_equal(
            self.R[:, None] @ self.R[None], self.R[u]
        )
        self.carry = c // 12
        self.aut = list(normalizers(self))

    def quotient(self, n):
        a = np.arange(n * self.p)
        i, r = a // n, a % n
        p = self.tab[i[:, None], i]
        c = self.carry[i[:, None], i] + r[:, None] + self.s[i, None] * r
        tab = n * p + (c % n)
        assert np.array_equal(
            np.sort(tab, axis=1), np.broadcast_to(a, tab.shape)
        ) and np.array_equal(
            np.sort(tab, axis=0), np.broadcast_to(a[:, None], tab.shape)
        )
        return tab, c // n

    def maps(self, n, tab):
        ix = np.arange(n * self.p)
        i, r = ix // n, ix % n
        aset = set()
        ans = []
        for e, b, sh, p, L in self.aut:
            y = p[i] * n + (e * r + L[i]) % n
            assert np.array_equal(np.sort(y), ix) and np.array_equal(
                y[tab], tab[np.ix_(y, y)]
            )
            name = y.tobytes()
            if name not in aset:
                ans.append(y)
                aset.add(name)
        return ans


def act_key(v, sign, rot):
    a, b, s = v
    return ((sign * a + (rot if b < 0 else 0)) % 12, b, s)


def normalizers(G):
    rotations = range(12) if any(x[1] < 0 for x in G.point) else [0]
    shifts = range(24) if -1 in G.s else [0]
    for e, b in product([1, -1], rotations):
        p = [G.where.get(act_key(v, e, b)) for v in G.point]
        if None in p:
            continue
        p = Z(p)
        for a in shifts:
            dif = e * G.t + (G.s == -1) * a - G.t[p]
            if not (dif % 12).any():
                yield e, b, a, p, dif // 12


def canonical(ops, den=12, proper=True):
    """t is a numerator over den in the period of the group being compared.
    Normalize the common offset of all orientation-reversing axial operations."""
    angles = range(12) if any(x[1] == -1 for x in ops) else [0]
    best = None
    for e, theta in product([1, -1], angles):
        for mirror in [1] if proper else [1, -1]:
            rows = sorted([(*act_key(x[:3], e * mirror, theta), e * x[3]) for x in ops])
            off = next((t for _, _, s, t in rows if s < 0), 0)
            candidate = tuple(
                (a, b, s, Q((t - (off if s < 0 else 0)) % den, den))
                for a, b, s, t in rows
            )
            if best is None or candidate < best:
                best = candidate
    return best


def witness(ops, den, D, proper=True):
    for e, b in product([1, -1], range(12)):
        for det in [1] if proper else [1, -1]:
            new = [act_key(x[:3], e * det, b) for x in ops]
            if len(new) != D.p or set(new) != set(D.where):
                continue
            p = Z([D.where[v] for v in new])
            s = D.s[p]
            assert den % 12 == 0
            need = (D.t[p] * (den // 12) - e * Z([x[-1] for x in ops])) % den
            a = next((int(n) for sign, n in zip(s, need) if sign < 0), 0)
            if np.array_equal(need, (s == -1) * a):
                return e, b, a, 2 * den, p, det
    return None


def families():
    groups = {
        i: Parent(i, hm, ops, generators) for i, hm, ops, generators in parse_cr(3)
    }
    assert (2, 1, 1, 6) in groups[75].op and (6, -1, 1, 6) in groups[7].op
    catalog = {canonical(G.op): G.num for G in groups.values()}
    assert len(catalog) == 75
    mirror = defaultdict(list)
    for g, G in groups.items():
        mirror[canonical(G.op, proper=False)].append(g)
    pairs = sorted(k for k in mirror.values() if len(k) > 1)
    assert pairs == [
        [24, 26],
        [31, 33],
        [43, 44],
        [47, 48],
        [54, 58],
        [55, 57],
        [63, 67],
        [64, 66],
    ]
    fr = {}
    for i, label, ops, gens in parse_cr(2):
        g = catalog[canonical(ops)]
        assert witness(ops, 12, groups[g]) is not None
        fr[g] = (i, label)
    assert sorted(fr, key=lambda k: fr[k][0]) == [1, 3, 10, 4, 5, 18, 19]
    return groups, catalog, fr
