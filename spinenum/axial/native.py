"""Direct 1D and 2D groups with one periodic axis. No 3D data are needed.
All spectral phases are integers in units of one turn / (2n).
The nonperiodic y coordinate is never reduced modulo an integer.
"""

import itertools as it
import math
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class Parent:
    name: str
    # b flips y, m reverses x. The two shifts are specified in half periods.
    has_b: bool = False
    delta: int = 0
    has_m: bool = False
    mu: int = 0
    flips_y_on_m: bool = False


parents = {
    "C": {1: Parent("p1"), 2: Parent("pm", has_m=True)},
    "F": {
        1: Parent("p1"),
        2: Parent("p2", has_m=True, flips_y_on_m=True),
        3: Parent("p1m1", has_m=True),
        4: Parent("p11m", True),
        5: Parent("p11g", True, 1),
        6: Parent("p2mm", True, 0, True),
        7: Parent("p2mg", True, 1, True, 1),
    },
}


def operations(P, n):
    # T^j b^u m^v, represented by (x sign, y sign, twice x translation).
    out = {}
    for v, u, j in it.product(range(1 + P.has_m), range(1 + P.has_b), range(n)):
        key = (
            (-1) ** v,
            (-1) ** (u + v * P.flips_y_on_m),
            (2 * j + u * P.delta + v * P.mu) % (2 * n),
        )
        assert key not in out
        out[key] = j, u, v
    assert len(out) == n * (1 + P.has_b) * (1 + P.has_m)
    return out


def blocks(P, n):
    # A=<T,b> is finite abelian, possibly cyclic. m inverts A if present.
    for q in range(0, 2 * n, 2):
        for r in [P.delta * q // 2, P.delta * q // 2 + n] if P.has_b else [0]:
            if (q, r) in [(0, 0), (0, n), (n, 0), (n, n)]:
                for e in range(1 + P.has_m):
                    yield (q, r, e)
            elif (q, r) < ((-q) % (2 * n), (-r) % (2 * n)):
                yield (q, r, -1)


def degree(t):
    return 2 if t[2] < 0 else 1


def spec(block, j, u, v, n):
    q, r, e = block
    a = j * q + u * r
    if e >= 0:
        return ((a + e * n * v) % (2 * n),)
    if v:
        return (0, n)
    return (a % (2 * n), (-a) % (2 * n))


def kernel_type(mode, n, elements, S):
    K = [xyz for xyz, ph in zip(elements, S, strict=True) if not any(ph)]
    parts = {xy[:2]: xy[2] for xy in K}
    assert len(parts) == len(K) and parts[1, 1] == 0
    if mode == "C":
        return len(K)
    if len(K) == 1:
        return 1
    if (1, -1) in parts:
        assert parts[1, -1] in (0, n)
        return (4 if len(K) == 2 else 6) + int(parts[1, -1] == n)
    assert len(K) == 2
    return 2 if (-1, -1) in parts else 3


def signature(S, ops, n):
    # Changing the axial origin by 1/2 adds one T to every reversing section.
    # An even shift is inner. Flipping the two axes in a frieze group
    # inverts A and makes no additional identification for a real character.

    shifted = tuple(S[x, y, (a + (1 - x)) % (2 * n)] for x, y, a in ops)
    return min(tuple(S.values()), shifted)


def generate(mode, i, n):
    P = parents[mode][i]
    ops = operations(P, n)
    basis = list(blocks(P, n))
    classes = {}
    raw = Counter()
    spec0 = {t: [spec(t, *j, n) for j in ops.values()] for t in basis}
    for count in range(1, 4):
        for t in it.combinations_with_replacement(basis, count):
            d = sum(map(degree, t))
            if d > 3:
                continue
            if math.lcm(*(2 * n // math.gcd(2 * n, b[0]) for b in t)) != n:
                continue
            S = {
                xyz: tuple(sorted(z for b in t for z in spec0[b][j]))
                for j, xyz in enumerate(ops)
            }
            kernel_parent = kernel_type(mode, n, ops, S.values())
            k = signature(S, ops, n)
            if k not in classes:
                classes[k] = [kernel_parent, d, 0]
            assert classes[k][:2] == [kernel_parent, d]
            classes[k][2] += 1
            raw[d] += 1
    return ops, classes, raw


if __name__ == "__main__":
    for f, groups in parents.items():
        for g, P in groups.items():
            c = Counter()
            for n in range(1, 13):
                op, classes, raw = generate(f, g, n)
                c.update(d for kernel_parent, d, r in classes.values())
            print(f, g, P.name, *[c[d] for d in (1, 2, 3)], sum(c.values()))
