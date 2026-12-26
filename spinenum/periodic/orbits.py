"""HNF lattices, lifted finite quotients, real direct sums and orbit partitions."""

from functools import lru_cache
from itertools import product

import numpy as np

from .affine import Z, adj, det, key


def freeze(w):
    return np.asarray(w, dtype="<i4").tobytes()


@lru_cache(None)
def hnf(r, n):
    allH = []
    # Independent traversal in the opposite diagonal order from production.
    for c in range(n, 0, -1) if r == 3 else [1]:
        if n % c:
            continue
        for b in range(n // c, 0, -1):
            if n % (b * c):
                continue
            a = n // (b * c)
            for x in range(a):
                for y, z in product(range(a), range(b)) if r == 3 else [(0, 0)]:
                    allH.append([[a, x, y], [0, b, z], [0, 0, c]])
    A = Z(allH)
    B = Z([adj(h) for h in A])
    assert len(A) == len(set(map(key, A)))
    pred = (
        sum(
            a * a * b
            for a in range(1, n + 1)
            for b in range(1, n // a + 1)
            if not n % (a * b)
        )
        if r == 3
        else sum(i for i in range(1, n + 1) if not n % i)
    )
    assert len(A) == pred
    return A, B


def triangular(y, H):
    # Reduce by actual columns, from the bottom up, without an inverse lookup.
    x = y.copy()
    for c in (2, 1, 0):
        t = x[..., c] // H[c, c]
        x[..., c] -= t * H[c, c]
        for d in range(c):
            x[..., d] -= t * H[d, c]
    assert np.min(x) >= 0 and (x < np.diag(H)).all()
    return (x[..., 0] * H[1, 1] + x[..., 1]) * H[2, 2] + x[..., 2]


def dualkey(P, n):
    # Sorted dual subgroup of (Z/n)^3. Equality is exactly equality of lattices.
    return tuple(sorted(map(int, ((P % n) @ Z([n * n, n, 1])))))


class Factor:
    def __init__(self, G, n, H, db):
        self.n = n
        self.H = H
        self.Ad = adj(H)
        self.V = V = Z(list(product(*(range(int(a)) for a in np.diag(H)))))
        assert len(V) == n and det(H) == n and not np.any((self.Ad @ G.R @ H) % n)
        # Characters of T0/Tm are rows of H^{-1} with integral coefficients.
        self.dual = (V @ self.Ad) % n
        assert len(set(map(key, self.dual))) == n
        self.lattice = dualkey(self.dual, n)
        # Element ordering: a point-operation index followed by the lift index.
        P = G.p * n
        rot = np.repeat(np.arange(G.p), n)
        u = V[np.arange(P) % n]
        R = G.R[rot]
        shift = G.T[rot] + 12 * u
        prod = G.tab[rot[:, None], rot]
        y = shift[:, None, :] + (R @ shift.T).transpose(0, 2, 1) - G.T[prod]
        assert not (y % 12).any()
        self.T = n * prod + triangular(y // 12, H)
        assert np.array_equal(self.T[0], np.arange(P)) and np.array_equal(
            self.T[:, 0], self.T[0]
        )
        # Check solution against the full proposed table, not just its low degrees.
        self.e, self.C, self.low = db.get(self.T)
        self.reps = np.unique(self.C, return_index=True)[1]
        self.dim = self.low[:, 0, 0]
        self.index = {freeze(x): j for j, x in enumerate(self.low)}
        assert len(self.index) == len(self.low)
        # Store each irrep kernel as a bitset over *all* quotient elements.
        self.ker = []
        for x in self.low:
            mask = np.all(x == x[0], axis=1)[self.C]
            self.ker.append(
                int.from_bytes(np.packbits(mask, bitorder="little").tobytes(), "little")
            )

    def candidates(self):
        # Enumerate sorted multisets recursively, independently of the dimension partitions.
        n = len(self.ker)
        mask = (1 << self.n) - 2

        def step(start, weight, ir, h):
            for j in range(start, n):
                d = weight + int(self.dim[j])
                if d > 3:
                    continue
                x = ir + (j,)
                a = h & self.ker[j]
                yield x, d, a.bit_count(), not bool(a & mask)
                if d < 3:
                    yield from step(j, d, x, a)

        yield from step(0, 0, (), (1 << len(self.T)) - 1)

    def transport(self, G, a, p, carry, target):
        assert not np.any((target.Ad @ a @ self.H) % self.n) and target.e == self.e
        # Conjugating every lift, including the section carry.
        v = Z(carry)[:, None, :] + (self.V @ a.T)[None, :, :]
        perm = (self.n * p[:, None] + triangular(v, target.H)).ravel()
        assert np.array_equal(np.sort(perm), np.arange(len(perm)))
        assert np.array_equal(perm[self.T], target.T[np.ix_(perm, perm)])
        x = target.C[perm[self.reps]]
        assert np.array_equal(x[self.C], target.C[perm])
        assert np.array_equal(np.sort(x), np.arange(len(self.reps)))
        y = np.argsort(x)
        hm = tuple(target.index[freeze(row[y])] for row in self.low)
        assert sorted(hm) == list(range(len(self.low)))
        return hm


def components(G, Fs, items, lookup, gens, metric):
    # Union-find. Every edge is an allowed affine map. Different choices of
    # component root are normalized to the smallest global candidate index.
    n = Fs[0].n
    first = {f.lattice: i for i, f in enumerate(Fs)}
    assert len(first) == len(Fs)
    out = list(range(len(lookup)))
    moved = 0
    edges = 0

    def find(i):
        while out[i] != i:
            out[i] = out[out[i]]
            i = out[i]
        return i

    for a, p, carry, s, d in gens:
        inverse = det(a) * adj(a)
        targets = []
        nm = 0
        for j, f in enumerate(Fs):
            dest = first[dualkey(f.dual @ inverse, n)]
            targets.append(dest)
            if not items[j]:
                continue
            mapping = f.transport(G, a, p, carry, Fs[dest])
            metric["quotient_maps"] += 1
            for i, tup in items[j]:
                v = (dest, tuple(sorted(mapping[u] for u in tup)))
                h = lookup[v]
                nm += 1
                if h == i:
                    continue
                moved += 1
                x, y = find(i), find(h)
                if x != y:
                    out[max(x, y)] = min(x, y)
                    edges += 1
        assert sorted(targets) == list(range(len(Fs)))
        assert nm == len(lookup)
        metric["actions"] += nm
    ans = [find(i) for i in range(len(out))]
    assert len(set(ans)) + edges == len(out)
    metric.update(moved=moved, links=edges)
    return ans
