"""Magnetic Wyckoff positions and moment constraints, in operation coordinates."""

from __future__ import annotations

import ast
import csv
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path
import re
import string

import numpy as np

from .operations import integral
from .periodic.affine import from_inputs
from .sweep import axial_inputs
from .axial.census import indices

DATA = Path(__file__).resolve().parent / "data"


@lru_cache(None)
def parents():
    with (DATA / "sites/space.json").open(encoding="utf-8") as f:
        hall = json.load(f)["parents"]
    return {item["n"]: (item, hall[str(item["n"])]) for item in from_inputs("bulk")}


@lru_cache(None)
def plane_parents():
    return {
        (f, g): a
        for a in from_inputs("film")
        for f, g in [("SLG", a["n"]), ("SPLG", a["P"])]
        if g
    }


@lru_cache(None)
def axial_parents():
    _, _, fr = axial_inputs()
    return {
        ({"R": "SRG", "F": "SFG", "C": "SCG"}[f], value[0]): g
        for f, lookup in indices(fr).items()
        for g, value in lookup.items()
    }


@lru_cache(None)
def pyxtal(layer):
    path = "sites/layer.csv" if layer else "parents/axial/pyxtal-rod.csv"
    with (DATA / path).open(newline="", encoding="utf-8") as f:
        return {
            int(row[0]): ast.literal_eval(row[1])
            for row in list(csv.reader(f))[2:]
            if row
        }


@lru_cache(None)
def expression(s):
    q = np.zeros((3, 4), int)
    for j, expr in enumerate(s.replace(" ", "").split(",")):
        for term in re.findall(r"[+-]?[^+-]+", expr):
            if term[-1] in "xyz":
                v = term[:-1]
                q[j, "xyz".index(term[-1])] += 24 * int(
                    v + "1" if v in ("+", "-", "") else v
                )
            else:
                v = Fraction(term) * 24
                if v.denominator != 1:
                    raise ArithmeticError("Invalid site denominator")
                q[j, 3] += v.numerator
    return q


@lru_cache(None)
def representatives(f, g):
    """Parent-primitive affine representatives multiplied by 24."""
    out = []
    if f == "SSG":
        item, (hall, rows) = parents()[g]
        assert hall == item["hall"]
        U = np.array(item["U"])
        for letter, hm, _, _, m, P, x in rows:
            q = U @ np.column_stack((24 * np.array(P), x))
            out.append((letter, q, m // int(round(np.linalg.det(U))), hm))
        return out
    layer = f in ("SLG", "SPLG")
    if layer:
        item = plane_parents()[f, g]
        u = np.asarray(item["U"])
        parent = item["n"]
        scale = int(round(np.linalg.det(u)))
    else:
        parent = axial_parents()[f, g]
        axes = {
            "SRG": [0, 1, 2],
            "SFG": [2, 1 if parent in (3, 18, 19) else 0],
            "SCG": [2],
        }[f]
        scale = 1
    data = pyxtal(layer)[parent]
    for j, orbit in enumerate(data):
        q = expression(orbit[0])
        if layer:
            q = u @ q
            q[:2, 3] %= 24
            if f == "SPLG":
                q[2] = 0
        else:
            q = q[axes].copy()
            q[2 if f == "SRG" else 0, 3] %= 24
            q[:, :3] = 0
            q[:, : len(axes)] = expression(orbit[0])[np.ix_(axes, axes)]
        out.append(
            (string.ascii_lowercase[len(data) - 1 - j], q, len(orbit) // scale, None)
        )
    return out


def constraints(U):
    """Reynolds projector and a Cartesian pivot basis of the fixed spin space."""
    P = U.mean(axis=0)
    rank = int(round(np.trace(P)))
    if (
        not 0 <= rank <= 3
        or np.max(abs(P @ P - P)) > 1e-8
        or np.max(abs(P - P.T)) > 1e-8
    ):
        raise ArithmeticError("Invalid moment projector")
    B = np.zeros((3, 3))
    if rank:
        piv = max(
            combinations(range(3), rank),
            key=lambda x: round(abs(np.linalg.det(P[np.ix_(x, x)])), 9),
        )
        B[:, piv] = P[:, piv] @ np.linalg.inv(P[np.ix_(piv, piv)])
    if np.max(abs(U @ B - B)) > 1e-8:
        raise ArithmeticError("Invalid spin stabilizer")
    B[abs(B) < 1e-10] = 0
    P[abs(P) < 1e-10] = 0
    return rank, P, B


def positions(group):
    """Return the full orbit of each symbolic position, modulo Tm only.

    Each Q acts on [x,y,z,1]. Each moment basis acts on [mx,my,mz].
    Site constraints concern generic points of a stratum, before substitution.
    """
    ops = group.operations
    e = group._entry
    D = ops.R.shape[1]
    axes = list(ops.periodic_axes)
    n = group.ik
    den = 24 * n
    H = group.H
    if len(H) != D:
        full = np.eye(D, dtype=int)
        full[: len(H), : len(H)] = H
        H = full
    transform = group.setting @ integral(np.linalg.inv(H) * n)
    shift = integral(group.origin * den)
    N = ops.section_size
    t = integral(ops.t[:N] * den)
    sites = []
    for j, (letter, q, m, hm) in enumerate(representatives(group.family, group.parent)):
        Q = transform @ q
        Q[:, 3] += shift
        Q[axes, 3] %= den
        image = ops.R[:N] @ Q
        image[:, :, 3] += t
        image[:, axes, 3] %= den
        fixed = np.flatnonzero((image == Q).all((1, 2)))
        if len(fixed) * m * n != N or not len(fixed) or fixed[0] != 0:
            raise ArithmeticError(f"Invalid orbit-stabilizer count for {letter}")
        ids = (fixed[None] + np.arange(len(ops) // N)[:, None] * N).ravel()
        rank, P, B = constraints(ops.U[ids])
        first = np.unique(image.reshape(N, -1), axis=0, return_index=True)[1]
        first.sort()
        if len(first) != m * n:
            raise ArithmeticError(f"Invalid orbit size for {letter}")
        site = e["site"][j] if e else None
        if e and "mult" in e and e["mult"][j] != len(first):
            raise ArithmeticError(f"Website multiplicity mismatch for {letter}")
        sites.append(
            dict(
                letter=letter,
                mult=len(first),
                Q=Q / den,
                rank=rank,
                projector=P,
                basis=B,
                stabilizer=ids,
                site=site,
                site_symmetry=hm,
                orbit=image[first] / den,
                orbit_indices=first,
                moments=ops.U[first] @ B,
            )
        )
    if e and len(e["site"]) != len(sites):
        raise ArithmeticError("Wrong site list")
    return {
        "sites": sites,
        "Multiplicity": [s["mult"] for s in sites],
        "Wyckoff letter": [s["letter"] for s in sites],
        "Site symmetry": [s["site_symmetry"] for s in sites],
        "spin site symmetry": [s["site"] for s in sites],
    }
