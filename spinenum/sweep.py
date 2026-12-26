"""Compute exact finite orbits for each requested parent and translation index."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from math import prod

import numpy as np

from .axial import census, geometry
from .axial.compare import compare_native, sections
from .core.characters import native_libraries
from .core.realize import Realizer
from .periodic.affine import Parent, from_inputs, generators
from .periodic.enumerate import enumerate_index

# Family names and dimension pairs agree with the database, in (D,p) order.
FAMILIES = {
    "SSG": (3, 3, 230),
    "SLG": (3, 2, 80),
    "SPLG": (2, 2, 17),
    "SRG": (3, 1, 75),
    "SFG": (2, 1, 7),
    "SCG": (1, 1, 2),
}
AXIAL = {"R": "SRG", "F": "SFG", "C": "SCG"}


@dataclass
class Block:
    H: np.ndarray
    T: np.ndarray
    e: int
    classes: np.ndarray
    chars: np.ndarray
    lifts: np.ndarray
    rows: list

    def export(self):
        return dict(
            H=self.H.tolist(),
            lifts=self.lifts.tolist(),
            e=self.e,
            classes=self.classes.tolist(),
            characters=self.chars.tolist(),
            representatives=self.rows,
        )

    def check_actions(self, ik):
        if not self.rows:
            return (0, 0, 0.0)
        realizer = Realizer(self.T, self.e, self.classes, self.chars)
        check = native_libraries()[1]
        worst = 0.0
        tab = np.ascontiguousarray(self.T, dtype=np.int64)
        for row in self.rows:
            parts, d, it = row["parts"], row["d"], row["it"]
            u, ker, _, tr, orth = realizer.build(parts, d, it * ik)
            assert np.flatnonzero(ker).tolist() == row["kernel"]
            error = check(d, len(tab), tab, np.ascontiguousarray(u, dtype=np.float64))
            worst = max(worst, error, tr, orth)
            assert np.isfinite(worst) and worst < 1e-9
        return len(self.rows) * len(tab), len(self.rows) * len(tab) ** 2, worst


def representative(X, C, parts, d, it, orbit, ik):
    assert sum(int(X[j, 0, 0]) for j in parts) == d
    # For an orthogonal action the trace equals its dimension precisely at identity.
    masks = [np.all(X[j] == X[j, 0], axis=1)[C] for j in parts]
    kernel = np.flatnonzero(np.logical_and.reduce(masks))
    assert kernel[0] == 0 and not np.any((kernel > 0) & (kernel < ik))
    assert len(kernel) * it * ik == len(C) and len(set(kernel // ik)) == len(kernel)
    return dict(parts=list(parts), d=d, it=it, orbit_size=orbit, kernel=kernel.tolist())


def record(family, parent, n, R, T, axes, blocks, raw):
    D, p, _ = FAMILIES[family]
    assert R.shape[1:] == (D, D) and T.shape == (len(R), D) and len(axes) == p
    assert np.array_equal(R[0], np.eye(D)) and not T[0].any()
    num = Counter()
    copied = Counter()
    for block in blocks:
        assert block.H.shape == (p, p) and prod(map(int, block.H.diagonal())) == n
        assert block.lifts.shape == (n, p)
        for row in block.rows:
            d = row["d"]
            num[d] += 1
            copied[d] += row["orbit_size"]
    assert copied == raw
    summary = dict(
        family=family,
        D=D,
        p=p,
        parent=parent,
        ik=n,
        raw=sum(raw.values()),
        collinear=num[1],
        coplanar=num[2],
        noncoplanar=num[3],
        orbits=sum(num.values()),
    )
    spatial = dict(periodic_axes=axes, R=R.tolist(), t12=T.tolist())
    return summary, spatial, blocks


def periodic(mode, wanted, parent, indices, tables):
    for entry in from_inputs(mode):
        groups = [("SSG" if mode == "bulk" else "SLG", entry["n"])]
        if entry["P"]:
            groups.append(("SPLG", entry["P"]))
        selected = [(f, g) for f, g in groups if f in wanted and parent in (None, g)]
        if not selected:
            continue
        G = Parent(entry)
        gens = list(generators(G))
        for n in indices:
            factors, classes, raw = enumerate_index(G, n, gens, tables)
            reps = defaultdict(list)
            for j, parts, d, it, size in classes:
                F = factors[j]
                reps[j].append(representative(F.low, F.C, parts, d, it, size, n))
            blocks = [
                Block(F.H[: G.r, : G.r], F.T, F.e, F.C, F.low, F.V[:, : G.r], reps[j])
                for j, F in enumerate(factors)
            ]
            for f, g in selected:
                D, p, _ = FAMILIES[f]
                if f == "SPLG":
                    assert (G.R[:, 2, 2] == 1).all() and not G.T[:, 2].any()
                yield record(
                    f, g, n, G.R[:, :D, :D], G.T[:, :D], list(range(p)), blocks, raw
                )


@lru_cache(None)
def axial_inputs():
    groups, labels, fr = geometry.families()
    py = dict(geometry.parse_py())
    assert set(py) == set(groups)
    for g, G in groups.items():
        assert len(G.op) == len(py[g]) and set(G.op) == set(py[g])
    return groups, labels, fr


def axial(wanted, parent, indices, tables):
    groups, labels, fr = axial_inputs()
    profiles = census.indices(fr)
    for g, G in groups.items():
        selected = [
            (kind, AXIAL[kind], lookup[g][0])
            for kind, lookup in profiles.items()
            if g in lookup and AXIAL[kind] in wanted and parent in (None, lookup[g][0])
        ]
        if not selected:
            continue
        for n in indices:
            result = census.one_part(G, n, tables, groups, labels)
            law = G.quotient(n)[0]
            X, C = np.array(result["X"]), np.array(result["C"])
            rows = [
                representative(X, C, x["parts"], x["d"], x["it"], x["orbit"], n)
                for x in result["records"]
            ]
            raw = Counter(
                {d: result["stats"]["raw_" + k] for d, k in enumerate("LPN", 1)}
            )
            for kind, f, number in selected:
                if kind != "R":
                    assert compare_native(G, kind, n, result, fr) == len(rows)
                b = Block(
                    np.array([[n]]),
                    law,
                    result["e"],
                    C,
                    X,
                    np.arange(n).reshape(-1, 1),
                    rows,
                )
                yield record(f, number, n, *sections(G, kind), [b], raw)


def census_rows(families, parent, indices, tables):
    if "SSG" in families:
        yield from periodic("bulk", families, parent, indices, tables)
    if set(families) & {"SLG", "SPLG"}:
        yield from periodic("film", families, parent, indices, tables)
    if set(families) & set(AXIAL.values()):
        yield from axial(families, parent, indices, tables)
