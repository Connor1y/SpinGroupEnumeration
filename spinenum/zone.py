"""Reciprocal geometry and certified transport of known k strata to a new index."""

from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
from itertools import product

import numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection

from .operations import integral
from .standards.catalogue import _read, reference


def reduce_basis(basis):
    """LLL on a basis of at most three real row vectors, tracking the integer map."""
    M = np.eye(len(basis), dtype=int)
    i = 1
    while i < len(M):
        for j in reversed(range(i)):
            C = (M @ basis).T
            _, r = np.linalg.qr(C)
            q = round(r[j, i] / r[j, j])
            M[i] -= q * M[j]
        _, r = np.linalg.qr((M @ basis).T)
        if r[i, i] ** 2 + r[i - 1, i] ** 2 >= 0.75 * r[i - 1, i - 1] ** 2:
            i += 1
        else:
            M[[i - 1, i]] = M[[i, i - 1]]
            i = max(1, i - 1)
    if np.linalg.det(M) < 0:
        M[-1] *= -1
    return M


def polytope(rows):
    """First BZ of the row-basis cell, in fractional reciprocal coordinates.

    A finite set of half-spaces gives a superset. Equality of reciprocal
    primitive volumes certifies the intersection to the stated tolerance.
    """
    p = len(rows)
    if p == 1:
        return np.array([[-0.5], [0.5]]), [[0], [1]]
    B = np.linalg.inv(rows).T
    L = reduce_basis(B) @ B
    vol = abs(np.linalg.det(B))
    for q in (1, 2, 3, 4):
        grid = np.indices((2 * q + 1,) * p).reshape(p, -1).T - q
        V = grid[grid.any(axis=1)] @ L
        norm = np.linalg.norm(V, axis=1)
        planes = np.column_stack([V / norm[:, None], -norm / 2])
        verts = HalfspaceIntersection(planes, np.zeros(p)).intersections
        hull = ConvexHull(verts)
        if abs(hull.volume / vol - 1) < 1e-7:
            return verts @ np.linalg.inv(B), hull.simplices.tolist()
    raise ArithmeticError("The reciprocal cell could not be certified by volume")


def rot_key(E):
    return tuple(sorted(set(tuple(map(int, r.ravel())) for r in E)))


def signature(E):
    return tuple(sorted((round(np.linalg.det(x)), int(np.trace(x))) for x in E))


@lru_cache(None)
def atlas(family):
    return [
        (np.array(v["E"], int), v)
        for v in _read("zones", "actions")
        if v["family"] == family
    ]


@lru_cache(None)
def small(p):
    a = np.array(list(product((-1, 0, 1), repeat=p * p)), int).reshape(-1, p, p)
    det = np.rint(np.linalg.det(a)).astype(int)
    a = a[(det == 1) if p == 3 else (abs(det) == 1)]
    if p == 2:
        z = np.tile(np.eye(3, dtype=int), (len(a), 1, 1))
        z[:, :2, :2] = a
        z[:, 2, 2] = np.rint(np.linalg.det(a)).astype(int)
        a = z
    dist = abs(a - np.eye(3)).sum((1, 2))
    return a[np.argsort(dist, kind="stable")]


def fingerprint(R):
    return np.ascontiguousarray(R, dtype="<i8").reshape(-1, 9).view("V72").ravel()


def exact_match(E, targets, maps):
    """Find a unimodular conjugacy. All rotations, not just generators, must match."""
    inv = integral(np.linalg.inv(maps))
    for F, item in targets:
        where = np.arange(len(maps))
        goal = fingerprint(F)
        for u in E:
            if len(where) == 0:
                break
            if np.array_equal(u, np.eye(3)) or np.array_equal(u, -np.eye(3)):
                continue
            keys = fingerprint(maps[where] @ u @ inv[where])
            where = where[np.isin(keys, goal)]
        if len(where):
            i = where[0]
            A = maps[i]
            if not np.array_equal(A @ inv[i], np.eye(3)) or rot_key(
                A @ E @ inv[i]
            ) != rot_key(F):
                raise ArithmeticError("Mismatched reciprocal point action")
            return A, item
    return None


@lru_cache(4096)
def chart(family, key):
    p = 3 if family == "SSG" else 2
    E = np.array(key, dtype=int).reshape(-1, 3, 3)
    targets = []
    for F, item in atlas(family):
        if rot_key(F) == key:
            return np.eye(3, dtype=int), item
        if signature(F) == signature(E):
            targets.append((F, item))
    G = (E.transpose(0, 2, 1) @ E).sum(axis=0)
    B = np.eye(3, dtype=int)
    B[:p, :p] = reduce_basis(np.linalg.cholesky(G[:p, :p])).T
    seeds = small(p)
    S = integral(np.linalg.inv(B))
    hit = exact_match(E, targets, seeds @ S)
    if hit:
        return hit
    # A second finite search also covers a sheared conventional axis.
    for i, j, sign in product(range(p), range(p), (-1, 1)):
        if i == j:
            continue
        H = np.eye(3, dtype=int)
        H[i, j] = sign
        hit = exact_match(E, targets, H @ seeds @ S)
        if hit:
            return hit
    return None


def _axial(group, E):
    D = group.dimensions[0]
    a = group.operations.periodic_axes[0]
    q = np.zeros((3, D, 4), int)
    q[1, a, 0] = 12
    q[2, a, 1] = 24
    reverse = bool(np.any(E[:, a, a] < 0))
    return dict(
        names=["Γ:(0)", "Z:(1/2)", "Λ:(u)"],
        affine24=q.tolist(),
        star_size=[1, 1, 1 + int(reverse)],
        dimension=[0, 0, 1],
        path=[],
        path_coords={},
        periodic_axis=a,
        reciprocal_group="pm" if reverse else "p1",
        matched=True,
    )


def _conventions(family, E):
    found = chart(family, rot_key(E))
    if found is None:
        # No label beyond the origin is claimed without a certified chart.
        return dict(
            matched=False,
            names=["Γ:(0)"],
            affine24=[np.zeros((3, 4), int).tolist()],
            star_size=[1],
            dimension=[0],
            path=[],
            path_coords={},
        )
    A, item = found
    d = deepcopy(reference("acc/" + item["acc"]) if family == "SSG" else item)
    d.pop("E", None)
    d.update(matched=True, acc=item["acc"], mag_to_acc=A.tolist())
    d["affine24"] = (A.T @ d["affine24"]).tolist()
    if family == "SSG":
        d["stars24"] = [(A.T @ np.asarray(arms)).tolist() for arms in d["stars24"]]
        d["path_coords"] = {k: (A.T @ v).tolist() for k, v in d["path_coords"].items()}
    else:
        d["path"] = []
        d["path_coords"] = {}
        d["primitive_to_reciprocal"] = (
            np.asarray(d["primitive_to_reciprocal"]) @ integral(np.linalg.inv(A)).T
        ).tolist()
        d["reciprocal_to_primitive"] = (A.T @ d["reciprocal_to_primitive"]).tolist()
        d["reciprocal_affine24"] = d.pop("k_reciprocal_affine_24")
    return d


def intrinsic_zone(group):
    """Use a symmetry-averaged reference metric, never a claimed material metric."""
    from .extension import spatial

    G = spatial(group.family, group.parent)
    ops = group.operations
    axes = list(ops.periodic_axes)
    D = len(ops.R[0])
    p = len(axes)
    E = (1 - 2 * ops.anti[:, None, None]) * ops.R
    if group.family == "SPLG":
        E[:, 2, 2] = 1
    E = np.unique(E, axis=0)
    H = group.H[np.ix_(axes, axes)]
    r = G.rotations
    X = np.array([[1.21, 0.16, 0.09], [0.16, 1.62, -0.08], [0.09, -0.08, 2.13]])[:p, :p]
    metric = (r.transpose(0, 2, 1) @ X @ r).mean(0)
    C = H.T @ np.linalg.cholesky(metric)
    rows = np.eye(D)
    rows[np.ix_(axes, axes)] = C
    verts, faces = polytope(C)
    V = np.zeros((len(verts), D))
    V[:, axes] = verts
    z = _axial(group, E) if p == 1 else _conventions(group.family, E)
    z.update(
        direct_rows=rows.tolist(),
        vertices_magnetic=V.tolist(),
        faces=faces,
        effective_acc=E.tolist(),
        reference_metric=True,
        catalogued=False,
    )
    return z
