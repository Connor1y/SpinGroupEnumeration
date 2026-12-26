"""Generate commensurate SSG and SLG orbits. SPLG is the normal-trivial slice."""

from collections import Counter

import numpy as np

from .orbits import Factor, components, hnf


def lattices(group, n):
    matrices, adjugates = hnf(group.r, n)
    ok = np.ones(len(matrices), dtype=bool)
    for R in group.R:
        ok &= ~((adjugates @ R @ matrices) % n).any(axis=(1, 2))
    # The proof traverses diagonal parameters backwards. Returning (a,b,x,y,z)
    # order here preserves the representative choice in the reference census.
    return sorted(
        matrices[ok], key=lambda h: (h[0, 0], h[1, 1], h[0, 1], h[0, 2], h[1, 2])
    )


def catalogue_order(factor, parts):
    """Historical order within one lattice, independent of the search walk."""
    if len(parts) == 1:
        return 0, parts
    if len(parts) == 2 and sum(factor.dim[j] for j in parts) == 3:
        return 1, tuple(sorted(parts, key=lambda j: factor.dim[j]))
    return len(parts), parts


def enumerate_index(group, n, actions, tables):
    """Return all invariant lattices, orbit representatives and counts by spin span."""
    factors = [Factor(group, n, H, tables) for H in lattices(group, n)]
    packed = []
    lookup = {}
    items = [[] for _ in factors]
    raw = Counter()
    for j, F in enumerate(factors):
        valid = (entry for entry in F.candidates() if entry[3])
        for parts, d, kernel_size, _ in sorted(
            valid, key=lambda t: catalogue_order(F, t[0])
        ):
            idx = len(packed)
            assert (j, parts) not in lookup and group.p % kernel_size == 0
            packed.append((j, parts, d, group.p // kernel_size))
            lookup[j, parts] = idx
            items[j].append((idx, parts))
            raw[d] += 1
    parts = (
        components(group, factors, items, lookup, actions, Counter()) if factors else []
    )
    freq = Counter(parts)
    reps = []
    for i, (j, blocks, d, it) in enumerate(packed):
        root = parts[i]
        assert root <= i and packed[root][2:] == (d, it)
        if root == i:
            assert all(0 <= x < len(factors[j].low) for x in blocks)
            reps.append((j, blocks, d, it, freq[i]))
    assert sum(row[-1] for row in reps) == sum(raw.values()) == len(packed)
    return factors, reps, raw
