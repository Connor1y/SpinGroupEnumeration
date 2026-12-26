"""Compare the native frieze/chain enumeration with the embedded rod calculation."""

from collections import Counter
from math import lcm

import numpy as np

from ..core.characters import powers
from . import native
from .census import indices


def sections(G, profile):
    """Retain each physical coordinate frame, including the direction of the period."""
    axes = {"R": [0, 1, 2], "F": [2, 1 if G.num in (3, 18, 19) else 0], "C": [2]}[
        profile
    ]
    removed = sorted(set(range(3)) - set(axes))
    for i in removed:
        assert (G.R[:, i, :] == np.eye(3, dtype=int)[i]).all()
        assert (G.R[:, :, i] == np.eye(3, dtype=int)[i]).all()
    rotation = G.R[:, axes, :][:, :, axes]
    translation = np.zeros((G.p, len(axes)), dtype=np.int64)
    axis = 2 if profile == "R" else 0
    translation[:, axis] = G.t
    return rotation, translation, [axis]


def compare_native(G, profile, n, part, fr):
    """Match *whole* characters, with one common origin choice for the entire group.

    Embed both exact coefficient systems in Z[zeta_lcm(e,2n)] before comparing.
    This avoids evaluating an angle numerically or matching by counts alone.
    """
    labels = indices(fr)[profile]
    parent = labels[G.num][0]
    spatial, translation, _ = sections(G, profile)
    ops, classes, raw = native.generate(profile, parent, n)
    original = []
    for a, t in zip(spatial, translation, strict=True):
        assert t[0] % 6 == 0
        for j in range(n):
            original.append(
                (
                    int(a[0, 0]),
                    int(a[1, 1]) if profile == "F" else 1,
                    int(2 * j + t[0] // 6),
                )
            )
    assert len(ops) == len(original) and set(ops) == set(original)
    e = part["e"]
    E = lcm(e, 2 * n)
    z = powers(E)[0]
    pending = {}
    for spec, properties in classes.items():
        word = {
            op: tuple(z[np.array(angles) * (E // (2 * n))].sum(axis=0))
            for op, angles in zip(ops, spec, strict=True)
        }
        name = native.signature(word, ops, n)
        assert name not in pending
        pending[name] = tuple(properties)
    X = np.array(part["X"], dtype=np.int64)
    C = np.array(part["C"])
    embedded = X @ z[np.arange(X.shape[2]) * (E // e)]
    tally = Counter()
    for row in part["records"]:
        values = embedded[row["parts"]].sum(axis=0)[C]
        word = {op: tuple(val) for op, val in zip(original, values, strict=True)}
        name = native.signature({op: word[op] for op in ops}, ops, n)
        assert pending.pop(name) == (
            labels[row["kernel_parent"]][0],
            row["d"],
            row["orbit"],
        )
        tally[row["d"]] += row["orbit"]
    assert not pending and raw == tally
    return len(classes)
