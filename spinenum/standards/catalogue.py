"""Bind a *verified* enumeration order to the six-family conventions."""

from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "data/catalogue"
MAX_IK = 12
RELEASE = "six-20261225.2"
AUTHORITY = "addd3bd7d75e308f5e6615c3a719a94d39dec44021b0a149ed92c23f2b971dcd"


class CatalogueError(RuntimeError):
    """The requested site setting or the verified matching order is unavailable."""


@lru_cache(1)
def digests():
    return {
        key: sha
        for sha, key in (
            line.split()
            for line in (ROOT / "reference/profiles.sha256").read_text().splitlines()
        )
    }


@lru_cache(10)
def _archive(family):
    return zipfile.ZipFile(REFERENCE / (family + ".zip"), "r")


@lru_cache(144)
def _read(archive, member):
    try:
        return json.loads(_archive(archive).read(member + ".json"))
    except (KeyError, FileNotFoundError, zipfile.BadZipFile, ValueError) as exc:
        raise CatalogueError(
            f"Missing or damaged {RELEASE} reference {archive}/{member}"
        ) from exc


def reference(name):
    return _read("conventions", name)


def catalogue_info():
    data = reference("manifest")
    if (data["release"], data["authority"], data["schema"]) != (RELEASE, AUTHORITY, 1):
        raise CatalogueError("Incompatible reference version")
    return deepcopy(data)


def records(counts, spatial, blocks):
    """Refuse to name records if the precise orbit representatives have changed."""
    catalogue_info()
    family, g, k = counts["family"], counts["parent"], counts["ik"]
    tag = f"{family}/{g}/{k}"
    row = {**counts, **spatial, "blocks": [b.export() for b in blocks]}
    data = json.dumps(row, sort_keys=True, separators=(",", ":")).encode("ascii")
    if digests().get(tag) != hashlib.sha256(data).hexdigest():
        raise CatalogueError("Changed representative ordering or basis in " + tag)
    if not counts["orbits"]:
        return []
    match = _read(family, f"{g}/{k}")
    if len(match) != counts["orbits"]:
        raise CatalogueError("Wrong number of identifiers for " + tag)
    return match


def zone_data(family, e, ops):
    """Return all site BZ fields, preserving the variables in each k stratum."""
    if family == "SSG":
        mesh = reference("mesh/" + str(e["mesh"]))
        zone = deepcopy(reference("acc/" + e["acc"]))
        B = np.rint(np.linalg.inv(e["A"])).astype(int)
        zone.update(
            acc=e["acc"],
            magnetic_geometry=mesh["magnetic_geometry"],
            direct_rows=(B.T @ mesh["direct_rows"]).tolist(),
            vertices_magnetic=(np.asarray(mesh["vertices_magnetic"]) @ B).tolist(),
            faces=deepcopy(mesh["faces"]),
        )
        return zone
    z = deepcopy(e["zone"])
    if family in ("SLG", "SPLG"):
        frame = e["frames"]
        for k in (
            "acc",
            "acc_group",
            "projected_group",
            "reciprocal_group",
            "primitive_to_reciprocal",
            "reciprocal_to_primitive",
            "direct_acc_index",
            "reciprocal_group_index",
        ):
            z[k] = deepcopy(frame[k])
        rr = ops.R * (1 - 2 * ops.anti)[:, None, None]
        if family == "SPLG":
            rr[:, 2, 2] = 1
        planar = rr.copy()
        planar[:, 2, 2] = 1
        actions = np.rint(np.linalg.inv(planar)).astype(int).transpose(0, 2, 1)
        standard = (
            np.asarray(frame["primitive_to_reciprocal"])
            @ actions
            @ frame["reciprocal_to_primitive"]
        )
        z.update(
            affine24=deepcopy(frame["k_mag_affine_24"]),
            reciprocal_affine24=deepcopy(frame["k_reciprocal_affine_24"]),
            effective=np.unique(planar, axis=0).tolist(),
            effective_acc=np.unique(rr, axis=0).tolist(),
            reciprocal_actions=np.unique(standard[:, :2, :2], axis=0).tolist(),
        )
    else:
        D = ops.R.shape[1]
        z["direct_rows"] = [r[:D] for r in z["direct_rows"][:D]]
        z["affine24"] = [v[:D] for v in z["affine24"]]
        z["effective"] = [[r[:D] for r in v[:D]] for v in z["effective"]]
    z["names"] = e["labels"].copy()
    # Only the bulk release publishes a segment sequence. Lower-dimensional
    # catalogues supply parameterized k lines, which should not be relabelled.
    z["path"] = []
    z["path_coords"] = {}
    return z


def frames(family, e, D):
    if family == "SSG":
        mesh = reference("mesh/" + str(e["mesh"]))
        B = np.rint(np.linalg.inv(e["A"])).astype(int)
        A = np.asarray(e["chart"]["mag_to_symbol"])
        q = np.asarray(reference("acc/" + e["acc"])["affine24"])
        t = np.asarray(e["chart"]["symbol_origin"])
        P = np.array(e["A"]) @ mesh["super_to_mag"]
        return dict(
            mag_to_acc=np.eye(3, dtype=int).tolist(),
            mag_to_parent=(np.linalg.inv(mesh["U"]) @ mesh["H"] @ B).tolist(),
            axis_to_mag=P.tolist(),
            axis_to_acc=P.tolist(),
            mag_to_symbol=A.tolist(),
            symbol_origin=t.tolist(),
            symbol_to_acc=np.linalg.inv(A).tolist(),
            symbol_to_acc_origin=(-np.linalg.inv(A) @ t).tolist(),
            spin_to_symbol=deepcopy(e["chart"]["spin_to_symbol"]),
            k_acc_to_axis=P.T.tolist(),
            k_acc_to_mag=np.eye(3, dtype=int).tolist(),
            k_acc_to_symbol=np.linalg.inv(A).T.tolist(),
            k_axis_affine_24=(P.T @ q).tolist(),
            k_mag_affine_24=q.tolist(),
        )
    frame = deepcopy(e["frames"])
    if family in ("SRG", "SFG", "SCG"):
        for k, v in frame.items():
            if k.endswith("origin"):
                frame[k] = v[:D]
            elif k == "k_mag_affine_24":
                frame[k] = [u[:D] for u in v]
            else:
                frame[k] = [r[:D] for r in v[:D]]
        frame.update(
            space_dimension=D,
            periodic_rank=1,
            spin_components=3,
            periodic_axes=[j == (2 if D == 3 else 0) for j in range(D)],
        )
    return frame


def coordinates(family, e, D):
    if family == "SSG":
        zone = reference("acc/" + e["acc"])
        return zone["names"], np.array(zone["affine24"])
    return e["labels"], np.array(e["frames"]["k_mag_affine_24"])[:, :D]
