"""Prove that no two members of a parent list are affinely equivalent."""

import math
from collections import Counter
from functools import lru_cache
from itertools import combinations, product

import numpy as np

from .affine import (
    IDENTITY,
    Parent,
    Shifts,
    Z,
    adj,
    block2,
    det,
    dimension,
    from_inputs,
    key,
    linears,
    rays,
)


def signature(G):
    def point(a):
        return (
            det(a),
            int(np.trace(a)),
            int(np.trace(a @ a)),
            int(a[2, 2]) if G.r == 2 else 0,
        )

    return tuple(sorted(point(a) for a in G.R))


@lru_cache(None)
def isos(r, start, end):
    # A^T W_t A = W_s
    M = Z(start).reshape(r, r)
    N = Z(end).reshape(r, r)
    if det(M) != det(N):
        return []
    inv = adj(N)
    vec = []
    for j in range(r):
        bound = [math.isqrt(int(M[j, j]) * int(inv[i, i]) // det(N)) for i in range(r)]
        assert max(bound) < 100
        vec.append(
            [
                Z(x)
                for x in product(*(range(-k, k + 1) for k in bound))
                if Z(x) @ N @ Z(x) == M[j, j]
            ]
        )
    ans = []
    for cols in product(*vec):
        a = Z(cols).T
        if det(a) not in ((1, -1) if r == 2 else (1,)):
            continue
        if np.array_equal(a.T @ N @ a, M):
            ans.append(a)
    return ans


def linear_list(source, target, dim, metric):
    g = source
    h = target
    r = g.r
    if (r == 2 and dim < 3) or (r == 3 and dim < 4):
        return [g.embed(a) for a in isos(r, key(metric[g.g]), key(metric[h.g]))]
    assert (r == 3 and dim == 4) or (r == 2 and dim == 3)
    if r == 3 and det(g.U) != det(h.U):
        return []
    B = []
    for bit in product([0, 1], repeat=4):
        b = Z(bit).reshape(2, 2)
        if abs(det(b)) != 1:
            continue
        a = block2(r, b)
        if r == 3:
            t = h.U @ a @ adj(g.U)
            if np.any(t % det(g.U)):
                continue
            a = t // det(g.U)
        assert (r == 3 and det(a) == 1) or (r == 2 and abs(det(a)) == 1)
        B.append(a)
    return B


def liftable(source, target, S, a, perm):
    inv = np.argsort(perm)
    rhs = (target.T - source.T[inv] @ a.T)[S.sel, : S.r].ravel()
    c = S.P @ rhs
    if (c[S.rank :] % 12).any():
        return False
    den = 12 * math.lcm(*S.ds)
    v = Z([0, 0, 0])
    y = Z([0] * S.r)
    for i, d in enumerate(S.ds):
        y[i] = int(c[i]) * (den // (12 * d))
    v[: S.r] = (S.V @ y) % den
    raw = den * (source.T @ a.T - target.T[perm]) + 12 * (IDENTITY - target.R[perm]) @ v
    assert not np.any(raw % (den * 12))
    return True


def audit(mode):
    grp = [Parent(x) for x in from_inputs(mode)]
    met = {}
    solver = {}
    types = {}
    labels = {}
    cnt = Counter()
    for G in grp:
        g = G.g
        r = G.r
        lab = signature(G)
        types[g] = dimension(G.R[:, :r, :r])
        labels[g] = lab
        if r == 3:
            assert types[g] == (
                6
                if g <= 2
                else 4
                if g <= 15
                else 3
                if g <= 74
                else 2
                if g <= 194
                else 1
            )
        elif types[g] == 3:
            assert all(
                np.array_equal(a[:2, :2], a[0, 0] * IDENTITY[:2, :2]) for a in G.R
            )
        if types[g] < (4 if r == 3 else 3):
            met[g] = sum(rays(G)[0])
        else:
            linears(G)
        solver[g] = Shifts(G)
    for G, T in combinations(grp, 2):
        cnt["pairs"] += 1
        if G.plane and T.plane:
            cnt["plane_pairs"] += 1
        g = G.g
        t = T.g
        if labels[g] != labels[t] or types[g] != types[t]:
            cnt["point_distinct"] += 1
            continue
        haveLinear = False
        solved = False
        for a in linear_list(G, T, types[g], met):
            ainv = det(a) * adj(a)
            p = [T.where.get(key(x), -1) for x in a @ G.R @ ainv]
            if -1 in p:
                continue
            assert sorted(p) == list(range(T.p))
            haveLinear = True
            cnt["tested_conjugations"] += 1
            if liftable(G, T, solver[t], a, Z(p)):
                solved = True
                break
        if solved:
            raise AssertionError(("two equivalent parents", mode, g, t))
        cnt["origin_distinct" if haveLinear else "lattice_distinct"] += 1
    assert (
        cnt["pairs"]
        == len(grp) * (len(grp) - 1) // 2
        == cnt["point_distinct"] + cnt["origin_distinct"] + cnt["lattice_distinct"]
    )
    if mode == "film":
        assert cnt["plane_pairs"] == 136
        assert sorted(G.plane for G in grp if G.plane) == list(range(1, 18))
    cnt["parents"] = len(grp)
    return cnt
