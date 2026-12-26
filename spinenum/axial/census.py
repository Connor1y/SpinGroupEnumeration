"""One translation lattice of each index. Integral real characters -> affine orbits."""

from collections import Counter
from functools import reduce
from itertools import combinations_with_replacement as comb
from itertools import product
from operator import and_

import numpy as np

from .geometry import Z, canonical, key, witness

line = {1: (1, "p1"), 10: (2, "pm")}
kinds = ["", "L", "P", "N"]


def indices(fr):
    return {"R": {g: (g, None) for g in range(1, 76)}, "F": fr, "C": line}


def product_of(ks):
    return reduce(and_, ks)


def transform(gens):
    ix = Z(list(range(len(gens[0]))))
    group = {key(x) for x in gens}
    assert key(ix) in group
    for g in gens:
        assert np.array_equal(np.sort(g), ix)
        for f in gens:
            assert key(g[f]) in group
    return sorted(group)


def image(tuple0, p):
    return tuple(sorted(p[j] for j in tuple0))


def orbital(t, actions):
    return {image(t, a) for a in actions}


def signs(X):
    return int.from_bytes(np.packbits(X, bitorder="little").tobytes(), "little")


def validate_profile(G, n, actions):
    # In the frieze and line views a proper coordinate change in 2D
    # reverses both axes or neither. Transverse operations are scalar.
    if G.num not in [1, 3, 10, 4, 5, 18, 19]:
        return
    for _, _, _, p, _ in G.aut:
        assert np.array_equal(p, np.arange(G.p))
    assert all(
        rot == 0 or not any(x[1] == -1 for x in G.point) for _, rot, _, _, _ in G.aut
    )


def tuples(X):
    one = [j for j, d in enumerate(X) if d == 1]
    two = [j for j, d in enumerate(X) if d == 2]
    for i in range(len(X)):
        yield (i,)
    for i, j in product(one, two):
        yield tuple(sorted((i, j)))
    for d in [2, 3]:
        yield from comb(one, d)


def klabel(G, n, mask, matches, groups):
    inds = [j for j in range(n * G.p) if mask >> j & 1]
    assert len(set(j // n for j in inds)) == len(inds)
    op = [(*G.point[j // n], int(G.t[j // n] + 12 * (j % n))) for j in inds]
    kernel_parent = matches[canonical(op, 12 * n)]
    H = groups[kernel_parent]
    e, b, a, den, p, det = witness(op, 12 * n, H)
    assert det == 1 and len(p) == H.p and H.p * (G.p // H.p) == G.p
    return kernel_parent, G.p // H.p, [e, b, a, den]


def one_part(G, n, db, groups, matches):
    T, _ = G.quotient(n)
    e, C, X = db.get(T, axial=True)
    D = X[:, 0, 0].tolist()
    assert set(D) <= {1, 2}, (G.num, n, D)
    ker = [signs(np.all(x == x[0], axis=1)[C]) for x in X]
    char = {x.tobytes(): j for j, x in enumerate(X)}
    reps = np.unique(C, return_index=True)[1]
    maps = G.maps(n, T)

    def irrep_map(y):
        perm = C[y[reps]]
        assert np.array_equal(perm[C], C[y])
        return Z([char[x[perm].tobytes()] for x in X])

    acts = transform([irrep_map(y) for y in maps])
    validate_profile(G, n, acts)
    mask = (1 << n) - 1
    candidates = {}
    all_sums = 0
    valid = Counter()
    for t in tuples(D):
        all_sums += 1
        k = product_of(ker[j] for j in t)
        if k & mask != 1:
            continue
        assert t not in candidates
        candidates[t] = k
        valid[sum(D[j] for j in t)] += 1
    classes = {}
    for t, k in sorted(candidates.items()):
        if t in classes:
            continue
        orb = orbital(t, acts)
        assert t == min(orb) and all(
            u in candidates and candidates[u].bit_count() == k.bit_count() for u in orb
        )
        assert all(u not in classes for u in orb)
        classes.update({u: t for u in orb})
    assert classes.keys() == candidates.keys()
    reps = sorted(set(classes.values()), key=lambda t: (sum(D[j] for j in t), t))
    byrep = Counter(classes.values())
    # Independent orbit count with the character-permutation action.
    for d in (1, 2, 3):
        fixed = sum(
            sum(image(t, u) == t for t in candidates if sum(D[i] for i in t) == d)
            for u in acts
        )
        assert fixed == len(acts) * sum(sum(D[i] for i in t) == d for t in reps)
    lookup = {}
    records = []
    serial = Counter()
    triv = next(j for j, val in enumerate(ker) if val == (1 << len(T)) - 1)
    for t in reps:
        k = candidates[t]
        d = sum(D[j] for j in t)
        if k not in lookup:
            lookup[k] = klabel(G, n, k, matches, groups)
        kernel_parent, it, w = lookup[k]
        assert k.bit_count() * it == G.p
        serial[kernel_parent, d] += 1
        records.append(
            dict(
                parts=list(t),
                d=d,
                kernel_parent=kernel_parent,
                it=it,
                j=serial[kernel_parent, d],
                orbit=byrep[t],
                key=f"R{G.num}.{kernel_parent}.{n}.{serial[kernel_parent, d]}.{kinds[d]}",
                w=w,
            )
        )
    address = {tuple(r["parts"]): r["key"] for r in records}
    for r in records:
        t = tuple(r["parts"])
        d = r["d"]
        tot = 3 - d
        r["decomp"] = "+".join(map(str, sorted(D[i] for i in t)))
        r["trivial"] = t.count(triv)
        r["seeds"] = max(Counter(t).values())
        r["pad"] = address[classes[tuple(sorted(t + (triv,) * tot))]]
        if d == 1:
            lift = 3 * t
        elif d == 2:
            if len(t) == 2:
                det = X[t[0], :, 0] * X[t[1], :, 0]
            else:
                # In O(2), det=-1 iff trace=0 and square has trace +2.
                rix = np.unique(C, return_index=True)[1]
                B = X[t[0]]
                det = np.where((~B.any(axis=1)) & (B[C[T[rix, rix]], 0] == 2), -1, 1)
            q = next(
                i
                for i, q in enumerate(X)
                if np.array_equal(det, q[:, 0]) and not q[:, 1:].any()
            )
            lift = tuple(sorted(t + (q,)))
        else:
            lift = t
        r["lift"] = address[classes[lift]]
        # Index of the actual spatial kernel, never reduce t modulo the parent period.
        assert n * r["it"] == len(T) // candidates[t].bit_count()
    for d in (1, 2):
        assert len({r["pad"] for r in records if r["d"] == d}) == sum(
            r["d"] == d for r in records
        )
    stat = dict(
        g=G.num,
        label=G.label,
        n=n,
        order=len(T),
        sum_candidates=all_sums,
        admissible=len(candidates),
        orbits=len(records),
        actions=len(acts),
        **{f"raw_{kinds[d]}": valid[d] for d in [1, 2, 3]},
        **{kinds[d]: sum(r["d"] == d for r in records) for d in [1, 2, 3]},
    )
    return dict(e=e, C=C.tolist(), X=X.tolist(), records=records, stats=stat)


def profiles(row, G, n, fr):
    names = {}
    nums = {}
    for k, tab in indices(fr).items():
        if G.num in tab:
            g = tab[G.num][0]
            kernel_parent = tab[row["kernel_parent"]][0]
            names[k] = f"{k}{g}.{kernel_parent}.{n}.{row['j']}.{kinds[row['d']]}"
            nums[k] = (g, kernel_parent)
    return names, nums
