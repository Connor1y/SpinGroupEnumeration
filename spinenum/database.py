"""A resumable local SQLite materialization. Published wheels contain no such database."""

from __future__ import annotations

from base64 import b64decode, b64encode
from contextlib import closing
from dataclasses import fields
import json
from pathlib import Path
import sqlite3
import zlib

import numpy as np

from .api import SpinGroup, _inputs, _kpoints, _sectors, enumerate_groups
from .extension import Law, spatial, Action
from .operations import Operations
from .representations import LittleGroup, Representation
from .standards.catalogue import RELEASE, AUTHORITY, CatalogueError
from .sweep import FAMILIES

STAMP = {
    "schema": 1,
    "catalogue": RELEASE,
    "authority": AUTHORITY,
    "extension": "ext1",
    "solver": "regular-1",
}
SCHEMA = """
create table provenance(stamp text not null);
create table groups(
 family text not null, parent integer not null, ik integer not null, ordinal integer not null,
 it integer not null, d integer not null, identifier text, record_id text,
 local_id text primary key, core blob not null, wp blob, bz blob,
 unique(family,parent,ik,ordinal), unique(family,identifier), unique(family,record_id));
create table representations(
 local_id text not null references groups(local_id), label text not null,
 spin text not null, rows integer not null, residual real not null,
 verified_all integer not null, body blob not null,
 primary key(local_id,label,spin)) without rowid;
create table complete(
 family text not null,parent integer not null,ik integer not null,request text not null,
 groups_count integer not null,table_count integer not null,
 primary key(family,parent,ik,request)) without rowid;
"""


def _encode(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "iufcb":
            raise ValueError("Non-numeric array")
        return dict(
            array64=b64encode(value.tobytes()).decode("ascii"),
            dtype=value.dtype.str,
            shape=value.shape,
        )
    if isinstance(value, Representation):
        return vars(value)
    raise TypeError(type(value).__name__)


def _decode(value):
    if set(value) == {"array64", "dtype", "shape"}:
        dtype = np.dtype(value["dtype"])
        if dtype.kind not in "iufcb" or dtype.hasobject:
            raise ValueError("Invalid array type")
        raw = b64decode(value["array64"], validate=True)
        return np.frombuffer(raw, dtype).reshape(tuple(value["shape"])).copy()
    return value


def pack(value):
    raw = json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        default=_encode,
    )
    return zlib.compress(raw.encode("utf-8"), 3)


def unpack(blob):
    return (
        None if blob is None else json.loads(zlib.decompress(blob), object_hook=_decode)
    )


def _core(group):
    out = {
        f.name: getattr(group, f.name)
        for f in fields(group)
        if f.name not in ("wp", "bz", "rep", "operations")
    }
    o = group.operations
    out["operations"] = dict(
        R=o.R, t=o.t, U=o.U, anti=o.anti, periodic_axes=o.periodic_axes
    )
    return pack(out)


def _restore(core, wp, bz):
    data = unpack(core)
    geo = data.pop("operations")
    axes = geo["periodic_axes"] = tuple(geo["periodic_axes"])
    H = data["H"][np.ix_(axes, axes)]
    law = Law(spatial(data["family"], data["parent"]), H, data["ik"])
    if data["extension"] is not None:
        data["extension"] = Action(*map(tuple, data["extension"]))
    op = Operations(**geo, law=law, spin_dimension=data["spin_dimension"])
    return SpinGroup(**data, operations=op, wp=unpack(wp), bz=unpack(bz))


def _restore_table(blob):
    obj = unpack(blob)
    for key in ("representations", "unitary"):
        obj[key] = tuple(
            Representation(**{**r, "parts": tuple(r["parts"])}) for r in obj[key]
        )
    return LittleGroup(**obj)


def _check(db):
    row = db.execute("select stamp from provenance").fetchone()
    if not row or json.loads(row[0]) != STAMP:
        raise CatalogueError("Incompatible database version. Select a different file.")


def _setup(db):
    names = {
        k for (k,) in db.execute("select name from sqlite_master where type='table'")
    }
    if names:
        if "provenance" not in names:
            raise CatalogueError("Refusing to modify an unrelated SQLite file")
        _check(db)
    else:
        db.executescript("begin;\n" + SCHEMA)
        db.execute("insert into provenance values(?)", (json.dumps(STAMP),))
        db.commit()
    db.execute("pragma foreign_keys=on")


class Database:
    """Open a completed or interrupted local build for read-only queries."""

    def __init__(self, path):
        self.path = Path(path).expanduser().resolve()
        self.db = sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)
        self.db.execute("pragma query_only=on")
        try:
            _check(self.db)
        except BaseException:
            self.close()
            raise

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def search(
        self, family=None, *, parent=None, ik=None, it=None, spin_dimension=None
    ):
        """Stream saved identifiers and available optional products, without loading arrays."""
        where = []
        args = []
        for key, val in (
            ("family", family.upper() if family else None),
            ("parent", parent),
            ("ik", ik),
            ("it", it),
            ("d", spin_dimension),
        ):
            if val is not None:
                where.append(key + "=?")
                args.append(val)
        sql = """select family,parent,ik,it,d as spin_dimension,ordinal,identifier,record_id,
                  local_id,wp is not null as wp,bz is not null as bz,
                  (select count(*) from representations r where r.local_id=g.local_id) as tables_count
                  from groups g"""
        if where:
            sql += " where " + " and ".join(where)
        cur = self.db.execute(sql + " order by family,parent,ik,ordinal", args)
        keys = [x[0] for x in cur.description]
        for row in cur:
            yield dict(zip(keys, row, strict=True))

    def _key(self, family, key):
        row = self.db.execute(
            "select local_id from groups where family=? and (identifier=? or record_id=? or local_id=?)",
            (family.upper(), key, key, key),
        ).fetchone()
        if row is None:
            raise KeyError((family, key))
        return row[0]

    def get_group(self, family, key, *, rep=False):
        """Read selected data without re-enumeration. rep=True loads every stored table."""
        uid = self._key(family, key)
        g = _restore(
            *self.db.execute(
                "select core,wp,bz from groups where local_id=?", (uid,)
            ).fetchone()
        )
        if rep:
            g.rep = {}
            for label, spin, body in self.db.execute(
                "select label,spin,body from representations where local_id=? order by label,spin",
                (uid,),
            ):
                g.rep.setdefault(label, {})[spin] = _restore_table(body)
        return g

    def representation(self, family, key, label, spin="double"):
        """Read exactly one saved matrix table. Never starts a calculation on a miss."""
        uid = self._key(family, key)
        label = {"Gamma": "Γ", "GM": "Γ"}.get(label, label)
        row = self.db.execute(
            "select body from representations where local_id=? and label=? and spin=?",
            (uid, label, spin),
        ).fetchone()
        if row is None:
            raise KeyError((family, key, label, spin))
        return _restore_table(row[0])


def _upsert_group(db, g, wp, bz):
    key = g.local_id
    present = db.execute(
        "select wp is not null,bz is not null from groups where local_id=?", (key,)
    ).fetchone()
    if not present:
        db.execute(
            "insert into groups values(?,?,?,?,?,?,?,?,?,?,null,null)",
            (
                g.family,
                g.parent,
                g.ik,
                g.ordinal,
                g.it,
                g.spin_dimension,
                g.identifier,
                g.record_id,
                key,
                _core(g),
            ),
        )
    if wp and (not present or not present[0]):
        db.execute("update groups set wp=? where local_id=?", (pack(g.wyckoff()), key))
    if bz and (not present or not present[1]):
        db.execute(
            "update groups set bz=? where local_id=?", (pack(g.brillouin_zone()), key)
        )
    return not present


def _save_table(db, g, label, spin, verify):
    row = db.execute(
        "select verified_all from representations where local_id=? and label=? and spin=?",
        (g.local_id, label, spin),
    ).fetchone()
    if row is not None and (row[0] or verify != "all"):
        return False
    table = g.representation(label, spin, verify=verify)
    payload = pack({f.name: getattr(table, f.name) for f in fields(table)})
    db.execute(
        "insert or replace into representations values(?,?,?,?,?,?,?)",
        (
            g.local_id,
            table.label,
            spin,
            len(table.representations),
            table.error,
            int(verify == "all"),
            payload,
        ),
    )
    return True


def build_database(
    path,
    family,
    *,
    parent=None,
    ik=None,
    max_ik=None,
    wp=False,
    bz=False,
    rep=False,
    kpoints=None,
    verify="generators",
    progress=None,
):
    """Generate or extend a portable SQLite file without rewriting completed work.

    Commits occur at most one group apart when storing electronic tables and
    every 32 groups otherwise. Progress callbacks receive one dict at the end
    of each committed parent/index pair. An interrupted pair is replayed,
    skipping saved tables. This store uses the release's default k parameters.
    Use group.representation(...,uvw=...) for other points along a line.
    """
    family, parent, indices = _inputs(family, parent, ik, max_ik)
    sectors = _sectors(rep)
    if not isinstance(wp, bool) or not isinstance(bz, bool):
        raise TypeError("wp and bz must be booleans")
    if verify not in ("generators", "all"):
        raise ValueError("verify must be 'generators' or 'all'")
    if kpoints is not None and not sectors:
        raise ValueError("kpoints requires rep")
    selection = _kpoints(kpoints)
    labels = None
    if selection:
        if any(u is not None for _, u in selection):
            raise ValueError(
                "The local store uses standard k parameters. Use group.representation for custom values."
            )
        aliases = {"Gamma": "Γ", "GM": "Γ"}
        if FAMILIES[family][1] == 1:
            aliases.update(G="Γ", u="Λ", Lambda="Λ", GP="Λ")
        labels = [aliases.get(k, k) for k, _ in selection]
        if len(labels) != len(set(labels)):
            raise ValueError("Repeated k label")
    request = json.dumps([wp, bz, sectors, labels, verify], separators=(",", ":"))
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    report = dict(
        path=str(path),
        profiles=0,
        skipped=0,
        groups=0,
        new_groups=0,
        tables=0,
        new_tables=0,
    )
    with closing(sqlite3.connect(path, timeout=30)) as db:
        _setup(db)
        for g0 in [parent] if parent is not None else range(1, FAMILIES[family][2] + 1):
            for n in indices:
                args = (family, g0, n, request)
                complete = db.execute(
                    "select groups_count,table_count from complete where family=? and parent=? and ik=? and request=?",
                    args,
                ).fetchone()
                if complete is not None:
                    count, tables = complete
                    report["skipped"] += 1
                else:
                    count = tables = 0
                    for group in enumerate_groups(family, parent=g0, ik=n):
                        report["new_groups"] += int(_upsert_group(db, group, wp, bz))
                        count += 1
                        if sectors:
                            for k in labels or group.k_labels:
                                for spin in sectors:
                                    report["new_tables"] += int(
                                        _save_table(db, group, k, spin, verify)
                                    )
                                    tables += 1
                        if sectors or count % 32 == 0:
                            db.commit()
                    db.execute(
                        "insert or replace into complete values(?,?,?,?,?,?)",
                        (*args, count, tables),
                    )
                    db.commit()
                report["profiles"] += 1
                report["groups"] += count
                report["tables"] += tables
                if progress is not None:
                    progress(
                        dict(
                            family=family,
                            parent=g0,
                            ik=n,
                            groups=count,
                            tables=tables,
                            skipped=complete is not None,
                        )
                    )
    return report
