"""Analytic cross-check of all 216 Pbcn orbits at translation index eight."""

from itertools import permutations, product

import numpy as np

from .core.tables import Tables
from .periodic.affine import IDENTITY, Z, det, key
from .sweep import census_rows


def check(tables):
    row, spatial, blocks = next(census_rows(["SSG"], 60, [8], tables))
    assert len(blocks) == 37 and (
        row["collinear"],
        row["coplanar"],
        row["noncoplanar"],
    ) == (0, 24, 192)
    diag = Z([np.diag(x) for x in spatial["R"]])
    t12 = Z(spatial["t12"])
    assert all(
        np.array_equal(np.diag(d), R) for d, R in zip(diag, spatial["R"], strict=True)
    )
    tau = t12 // 6
    assert (
        np.array_equal(tau * 6, t12)
        and np.array_equal(diag[1], [-1, -1, -1])
        and not tau[1].any()
    )
    squares = (diag + 1) * tau // 2
    glides = squares[[5, 7, 3]]
    assert np.array_equal(squares[[4, 5, 7]], IDENTITY)
    assert [
        q
        for q in permutations(range(3))
        if np.array_equal(glides[np.ix_(q, q)], glides)
    ] == [(0, 1, 2)]
    normal = list(product(range(16), range(2), range(2)))
    match = None
    total = 0
    for axis, r, u, rev in [(0, 4, 7, (5, 2)), (1, 5, 6, (4, 7)), (2, 7, 5, (4, 3))]:
        assert (diag[list(rev), axis] == -1).all()
        assert abs(det(Z([IDENTITY[axis], *squares[list(rev)]]))) == 1
        H = IDENTITY.copy()
        H[axis, axis] = 8
        (block,) = [b for b in blocks if np.array_equal(b.H, H)]
        assert block.e == 16
        ops = {
            (*key(diag[j]), int(tau[j, axis] + 2 * k)): 8 * j + k
            for j in range(8)
            for k in range(8)
        }
        # In the quotient elements have the form r^m p^b u^c.
        perm = [
            ops[(*key((diag[r] ** m) * ((-1) ** b) * (diag[u] ** c)), m)]
            for m, b, c in normal
        ]
        assert sorted(perm) == list(range(64))
        for i, (m, b, c) in enumerate(normal):
            for j, (q, d, f) in enumerate(normal):
                prod_index = ((m + (-1) ** b * q) % 16) * 4 + (b ^ d) * 2 + (c ^ f)
                assert block.T[perm[i], perm[j]] == perm[prod_index]
        lookup = {}
        for rep in block.rows:
            assert rep["orbit_size"] == 1
            value = block.chars[rep["parts"]].sum(0)[block.classes[perm]]
            assert value.shape == (64, 8) and key(value) not in lookup
            lookup[key(value)] = rep
        assert len(lookup) == 72
        for k, sigma in product((1, 3, 5, 7), (1, -1)):
            plane = np.zeros((64, 8), dtype=np.int64)
            for i, (m, b, c) in enumerate(normal):
                if b:
                    continue
                for t in (k * m, -k * m):
                    plane[i, t % 8] += sigma**c * (-1) ** ((t % 16) // 8)
            for signs in (None, *product((1, -1), repeat=3)):
                trace = plane.copy()
                if signs:
                    x, y, z = signs
                    for i, (m, b, c) in enumerate(normal):
                        trace[i, 0] += x**m * y**b * z**c
                rep = lookup.pop(key(trace))
                assert rep["d"] == 2 + int(signs is not None)
                assert rep["it"] == (8 if signs and signs[2] == -1 else 4)
                total += 1
                if (axis, k, sigma, signs) == (2, 7, 1, (-1, -1, -1)):
                    # r^2 translates along c. Reduce in Z[x]/(x^8+1).
                    assert trace[8].tolist() == [1, 0, 1, 0, 0, 0, -1, 0]
                    assert rep["kernel"] == [0] and match is None
                    match = rep
        assert not lookup
    assert match and total == 216
    return total, match


if __name__ == "__main__":
    total, example = check(Tables())
    print(f"Pbcn, index 8. Matched {total} types and {total * 64:,} exact traces.")
    print("60.1.8.73 expands c eightfold. Its translation trace is 1 + sqrt(2).")
    print(example)
