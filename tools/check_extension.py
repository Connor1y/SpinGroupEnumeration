"""Independent group-by-group comparison of the two enumeration algorithms."""

import argparse
from collections import Counter
import json
import math
import time

import numpy as np

from spinenum.core.realize import Realizer
from spinenum.core.tables import Tables
from spinenum.extension import (
    Action,
    Law,
    action_matrices,
    components,
    magnetic_lattice,
    normalize,
    spatial,
)
from spinenum.operations import integral
from spinenum.sweep import FAMILIES, census_rows


def recover(G, n, b, u):
    """Read the unique non-real plane and its sign complement from O(d)."""
    law = Law(G, b.H, n)
    assert np.array_equal(law.lifts, b.lifts)
    r = len(G.axes)
    i = law.residue(np.eye(r, dtype=int))
    a = u[:, :2, :2]
    assert np.max(abs(a @ a.transpose(0, 2, 1) - np.eye(2))) < 1e-8
    k = integral(np.arctan2(a[i, 1, 0], a[i, 0, 0]) * n / (2 * np.pi))
    eps = integral(np.linalg.det(a[::n]))
    phase = integral(np.arctan2(a[::n, 1, 0], a[::n, 0, 0]) * len(a) / (2 * np.pi))
    ell = sign = ()
    if u.shape[-1] == 3:
        ell = (u[i, 2, 2] < 0).astype(int)
        sign = (u[::n, 2, 2] < 0).astype(int)
    s = normalize(n, k, eps, phase, ell, sign)
    assert np.array_equal(magnetic_lattice(n, s.k, s.ell), b.H)
    actual, kernel, it = action_matrices(G, n, law, s)
    assert np.max(abs(np.trace(actual - u, axis1=1, axis2=2))) < 1e-8
    # In the scalar case SL(r,Z) can send any primitive weight to e_r.
    # The mod-two stabilizer has a single orbit on independent signs.
    if G.scalar:
        h = math.gcd(n, *s.k)
        k = (0,) * (r - 1) + (h,)
        if h == 2:
            ell = (1,) + (0,) * (r - 1)
        elif any(s.ell):
            ell = (0,) * (r - 1) + (1,)
        else:
            ell = s.ell
        s = Action(k, s.eps, s.angle, ell, s.sign)
    return s, kernel, it


def validate(family, parent, indices, *, fresh=False):
    tables = Tables(fresh=fresh, discover=max(indices) > 12)
    start = time.monotonic()
    total = Counter()
    families = list(FAMILIES) if family is None else [family]
    for counts, _, blocks in census_rows(families, parent, indices, tables):
        f, g, n = counts["family"], counts["parent"], counts["ik"]
        G = spatial(f, g)
        lookup = {}
        unmatched = {}
        for s, size, members in components(G, n, include_members=True):
            assert s not in unmatched
            unmatched[s] = size
            for t in members:
                assert t not in lookup
                lookup[t] = s
        assert (
            len(unmatched) == counts["orbits"]
            and sum(unmatched.values()) == counts["raw"]
        ), (f, g, n)
        for b in blocks:
            if not b.rows:
                continue
            real = Realizer(b.T, b.e, b.classes, b.chars)
            for row in b.rows:
                u = real.build(row["parts"], row["d"], n * row["it"])[0]
                s, kernel, it = recover(G, n, b, u)
                assert it == row["it"] and kernel.tolist() == row["kernel"]
                if s not in lookup:
                    raise ArithmeticError((f, g, n, s))
                assert unmatched.pop(lookup[s]) == row["orbit_size"], (f, g, n, s)
                total["actions"] += len(u)
                total[f] += 1
        assert not unmatched
        total["profiles"] += 1
        total["raw"] += counts["raw"]
        total["groups"] += counts["orbits"]
        if total["profiles"] % 200 == 0:
            print(
                f, g, n, total["groups"], round(time.monotonic() - start, 1), flush=True
            )
    print(
        json.dumps(
            dict(
                indices=list(indices),
                totals=dict(total),
                seconds=time.monotonic() - start,
            ),
            indent=2,
        )
    )
    return total


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family", choices=FAMILIES)
    p.add_argument("--parent", type=int)
    p.add_argument("--ik", nargs="+", type=int, default=[9, 10, 11, 12])
    p.add_argument("--gp", action="store_true")
    a = p.parse_args()
    if min(a.ik) < 9:
        p.error("All indices must exceed eight")
    if not __debug__:
        p.error("Keep assertions enabled")
    validate(a.family, a.parent, a.ik, fresh=a.gp)
