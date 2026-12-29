"""Build the lightweight six-family reference for the current release.

This optional maintainer step runs only on the verified six-family release. Its
output has no executable objects, user structures, credentials, or web server.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import time
import zlib

import numpy as np
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo
from contextlib import ExitStack, closing
from functools import lru_cache

from spinenum.sweep import census_rows
from spinenum.core.tables import Tables
from spinenum.core.realize import Realizer, spin_representatives
from .frames import change_of_basis

VERSION = "six-20261225.2"
AUTHORITY = "addd3bd7d75e308f5e6615c3a719a94d39dec44021b0a149ed92c23f2b971dcd"
ACCEPTED = {
    "dd156357fe89be0fc0957fe8837474c415b317655c741416a79e4e3d0137c835",
    "fba6f1b56159f6c6401d001dcb9676d101ca03c5a699a8fe96402f1e31fe70e7",
}
FAMILIES = ("SSG", "SLG", "SPLG", "SRG", "SFG", "SCG")
SOURCES = {
    "registry": "db/registry.sqlite",
    "rank": "rank.sqlite",
    "fig": "runtime/film/catalog.sqlite",
    "kt": "runtime/kit/catalog.sqlite",
    "mt": "runtime/kit/mat/ssg_trial.sqlite",
    "sym": "db/international.sqlite",
}
ARRAYS = ["runtime/rank/groups.csv", "public/SSG/app.js"]


def encode(v):
    return json.dumps(v, separators=(",", ":"), ensure_ascii=False).encode()


def sha(p):
    with p.open("rb") as f:
        h = hashlib.sha256()
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
        return h.hexdigest()


def verify(root):
    m = json.loads((root / "manifest.json").read_bytes())
    rev = hashlib.sha256(
        json.dumps(m["files"], sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if (
        rev != m["revision"]
        or rev not in ACCEPTED
        or m["data_release"] != VERSION
        or m["files"]["db/authority.json"] != AUTHORITY
    ):
        raise ValueError("This builder only accepts the audited reference release")
    for name in [*SOURCES.values(), *ARRAYS]:
        if sha(root / name) != m["files"][name]:
            raise ValueError(f"Source mismatch in {name}")
    return m


def emit(z, name, data):
    """Reproducible zip member. No executable objects are distributed."""
    header = ZipInfo(name + ".json")
    header.create_system = 3
    header.external_attr = 0o644 << 16
    z.writestr(header, encode(data), compress_type=ZIP_DEFLATED, compresslevel=6)


def parse(data):
    return json.loads(zlib.decompress(data))


def conventions(src, dst, m, db):
    cat = db["kt"]
    gamma = (
        (src / "public/SSG/app.js")
        .read_text(encoding="utf-8")
        .split("const GammaTables=")[1]
        .split("\n];", 1)[0]
        .strip()
        .rstrip(",")
    )
    gamma = json.loads(gamma + "]")
    assert len(gamma) == 32
    with ZipFile(dst / "conventions.zip", "x") as z:
        emit(z, "gamma", gamma)
        emit(
            z,
            "manifest",
            dict(
                release=VERSION,
                authority=AUTHORITY,
                index=m["index_build"],
                counts=m["counts"],
                schema=1,
            ),
        )
        for name, bz in cat.execute("select name,bz from acc order by name"):
            keys = (
                "names",
                "affine24",
                "dimension",
                "star_size",
                "stars24",
                "path",
                "path_coords",
                "metric",
                "geometry",
            )
            emit(z, "acc/" + name, dict(zip(keys, parse(bz), strict=True)))
        for i, H, U, enlarge, P, bz in cat.execute("select * from mesh order by id"):
            geom, C, V, F = parse(bz)
            emit(
                z,
                "mesh/" + str(i),
                dict(
                    H=json.loads(H),
                    U=json.loads(U),
                    enlarge=json.loads(enlarge),
                    super_to_mag=json.loads(P),
                    magnetic_geometry=geom,
                    direct_rows=C,
                    vertices_magnetic=V,
                    faces=F,
                ),
            )
        # The spin point group and the basis for its invariant vectors use the
        # same spin frame as the character and polarization tables.
        pol = {
            i: json.loads(data) for i, data in cat.execute("select id,data from pol")
        }
        table = {}
        for i, data in cat.execute("select id,data from spinpg order by id"):
            pg = parse(data)
            rank, status, expr, P, B = pol[pg["pol"]]
            table[i] = dict(
                spin_part=pg,
                rank=rank,
                status=status,
                components=expr,
                projector=P,
                basis=B,
            )
        emit(z, "polarization", table)


def ordinal_maps(src, db):
    labels = {}
    with (src / "runtime/rank/groups.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            for f, key in zip(
                FAMILIES[3:], ["rod_id", "frieze_id", "chain_id"], strict=True
            ):
                alias = row[key]
                if alias:
                    parent = int(alias[1:].split(".")[0])
                    labels.setdefault((f, parent, int(row["ik"])), []).append(alias)
    for f, g, k, name in db["fig"].execute(
        "select family,g,ik,identifier from groups order by rowid"
    ):
        labels.setdefault((f, g, k), []).append(name)
    return labels


def common(reg, f, identifier):
    a = reg.execute(
        "select r.*,z.chart from records r join charts z on z.family=r.family and z.identifier=r.identifier where r.family=? and r.identifier=?",
        (f, identifier),
    ).fetchone()
    if a is None:
        raise KeyError((f, identifier))
    if f != "SSG":
        assert identifier == a["record_id"]
    return dict(
        identifier=identifier,
        l=a["l"],
        it=a["it"],
        d=a["d"],
        acc=a["acc"],
        typ=a["typ"],
        symbol=a["display"],
        raw=a["raw"],
        slots=json.loads(a["slots"]),
        chart=json.loads(a["chart"]),
    )


def enrich_lower(f, alias, db):
    layer = f in ("SLG", "SPLG")
    c = db["fig" if layer else "rank"]
    field = "identifier" if layer else "alias"
    r = c.execute(
        "select * from groups where family=? and " + field + "=?", (f, alias)
    ).fetchone()
    ident = r["identifier"]
    x = parse(
        c.execute(
            "select body from data where dataset=?", (f + "/" + ident,)
        ).fetchone()[0]
    )
    e = common(db["registry"], f, ident)
    e.update(
        labels=x["labels"],
        little=x["little_symbols"],
        pol=x["pol"],
        site=[a["site"] for a in x["sites"]],
        mult=[a["mult"] for a in x["sites"]],
    )
    if layer:
        frames = (
            "mag_to_acc mag_to_symbol symbol_origin mag_to_parent parent_origin k_mag_affine_24 H mag_to_L0_primitive L0_to_acc projected_to_acc k_reciprocal_affine_24 primitive_to_reciprocal reciprocal_to_primitive direct_acc_index reciprocal_group_index"
        ).split()
        attrs = ("acc acc_group projected_group reciprocal_group").split()
        e["frames"] = {**{k: r[k] for k in attrs}, **{k: x[k] for k in frames}}
        e["A"] = (np.array(x["L0_to_acc"]) @ x["basis_to_L0"]).tolist()
        e["shift"] = (np.array(x["L0_to_acc"]) @ x["origin_to_L0"]).tolist()
        e["zone"] = {k: x[k] for k in ("direct_rows", "dimension", "star_size")}
        e.update(layer=int(x["slg"].split(".")[0]), basis=x["basis"])
        e["annotations"] = x["generator_translations"]
    else:
        e["basis"] = x["international"]["basis"]
        e["annotations"] = [
            v["translation"][: x["space_dimension"]]
            for v in x["international"]["symbol"]["generator_operations"]
        ]
        e["frames"] = x["frames"]
        e["zone"] = x["bz"]
        e["alias"] = alias
        e["rod"] = (
            int(x["rod"].split(".")[0].lstrip("R"))
            if isinstance(x["rod"], str)
            else x["rod"]
        )
    return e


def write_bulk(z, db):
    cat = db["kt"]
    mt = db["mt"]
    mats = np.stack(
        [
            np.frombuffer(u, "<f8").reshape(3, 3)
            for (u,) in mt.execute("select u from spin order by id")
        ]
    )
    wave = {
        i: np.array(json.loads(m)).reshape(3, 3).tolist()
        for i, m in mt.execute("select id,m from wave")
    }

    @lru_cache(2048)
    def little(i):
        return json.loads(
            cat.execute("select labels from little where id=?", (i,)).fetchone()[0]
        )

    total = 0
    for counts, _, blocks in census_rows(["SSG"], None, list(range(1, 13)), Tables()):
        g, k = counts["parent"], counts["ik"]
        rows = []
        for b in blocks:
            if not b.rows:
                continue
            realizer = Realizer(b.T, b.e, b.classes, b.chars)
            for row in b.rows:
                rec = f"B{g:03}-{k:02}-{len(rows) + 1:05}"
                ident = (
                    db["registry"]
                    .execute(
                        "select identifier from records where family='SSG' and record_id=?",
                        (rec,),
                    )
                    .fetchone()[0]
                )
                e = common(db["registry"], "SSG", ident)
                assert row["d"] == e["d"] and row["it"] == e["it"]
                mesh, chart, lit, spinpg = cat.execute(
                    "select geom,wave,little,spinpg from ssg where b=?", (rec,)
                ).fetchone()
                us = mt.execute("select us from grp where b=?", (rec,)).fetchone()[0]
                target = mats[np.frombuffer(zlib.decompress(us), "<i2")[: len(b.T)]]
                u = realizer.build(row["parts"], e["d"], k * e["it"])[0]
                S = change_of_basis(spin_representatives(u)[0], target)
                if not np.array_equal(S, np.eye(3)):
                    e["spin_basis"] = np.round(S, 13).tolist()
                # Read just the site symbols. WP positions, orbits and allowed
                # moments are recomputed from the Hall representatives at run time.
                raw = zlib.decompress(
                    cat.execute(
                        "select data from wyckoff where b=?", (rec,)
                    ).fetchone()[0]
                )
                site = json.loads(
                    raw.rsplit(b'"spin site symmetry":', 1)[1].rstrip()[:-1]
                )
                symbol = parse(
                    db["sym"]
                    .execute("select data from symbol where b=?", (rec,))
                    .fetchone()[0]
                )
                assert symbol["indices"] == e["slots"] and symbol["validation"] == "ok"
                e.update(
                    basis=symbol["basis"],
                    annotations=[
                        v["translation"]
                        for v in symbol["symbol"]["generator_operations"]
                    ],
                    mesh=mesh,
                    A=wave[chart],
                    little=little(lit),
                    pg=np.frombuffer(spinpg, "<u2").tolist(),
                    site=site,
                )
                rows.append(e)
        assert len(rows) == counts["orbits"]
        total += len(rows)
        emit(z, f"{g}/{k}", rows)
        if g % 25 == 0 and k == 12:
            print("SSG", g, total, flush=True)
    return total


def build(src, dst):
    if not __debug__:
        raise RuntimeError("Assertions are required")
    m = verify(src)
    start = time.monotonic()
    dst.mkdir(exist_ok=False, parents=True)
    with ExitStack() as stack:
        db = {}
        for name, path in SOURCES.items():
            c = stack.enter_context(
                closing(
                    sqlite3.connect(
                        (src / path).resolve().as_uri() + "?mode=ro&immutable=1",
                        uri=True,
                    )
                )
            )
            c.row_factory = sqlite3.Row
            db[name] = c
        conventions(src, dst, m, db)
        labels = ordinal_maps(src, db)
        for f in FAMILIES[1:] + FAMILIES[:1]:
            p = dst / (f + ".zip")
            total = 0
            with ZipFile(p, "x") as z:
                if f == "SSG":
                    total = write_bulk(z, db)
                else:
                    for (family, g, k), names in sorted(labels.items()):
                        if family != f:
                            continue
                        values = [enrich_lower(f, name, db) for name in names]
                        total += len(values)
                        emit(z, f"{g}/{k}", values)
            assert total == m["counts"][f]
            print(
                f,
                total,
                p.stat().st_size,
                round(time.monotonic() - start, 1),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    build(args.source, args.destination)
