"""Export only point actions and reciprocal conventions for extrapolation.

One example per arithmetic class suffices. All matches at run time require
exact conjugacy of the complete signed rotation sets in an integral basis.
"""

from contextlib import ExitStack, closing
from pathlib import Path
import argparse
import json
import sqlite3
import zlib
from zipfile import ZipFile

import numpy as np

from .build_catalogue import SOURCES, verify, emit, parse


def build(src, dst):
    verify(src)
    with ExitStack() as stack:
        con = {}
        for k in ("kt", "mt", "fig"):
            p = (src / SOURCES[k]).resolve()
            con[k] = stack.enter_context(
                closing(sqlite3.connect(p.as_uri() + "?mode=ro&immutable=1", uri=True))
            )
        atlas = []
        mt = con["mt"]
        signs = np.array(
            [
                int(round(np.linalg.det(np.frombuffer(blob, "<f8").reshape(3, 3))))
                for (blob,) in mt.execute("select u from spin order by id")
            ]
        )
        for acc, code in con["kt"].execute(
            "select acc,min(b) from ssg group by acc order by acc"
        ):
            us, raw, chart, name = mt.execute(
                "select us,mat,m,symbol from grp join cl on grp.cl=cl.id join geom on cl.j=geom.id join wave on cl.p=wave.id where b=?",
                (code,),
            ).fetchone()
            assert name == acc
            A = np.array(json.loads(chart)).reshape(3, 3)
            R = (
                np.frombuffer(zlib.decompress(raw), "<i2")
                .reshape(-1, 12)[:, :9]
                .reshape(-1, 3, 3)
            )
            R = A @ R @ np.rint(np.linalg.inv(A)).astype(int)
            s = signs[np.frombuffer(zlib.decompress(us), "<i2")]
            E = R[np.arange(len(s)) % len(R)] * s[:, None, None]
            atlas.append(dict(family="SSG", acc=acc, E=np.unique(E, axis=0).tolist()))
        for f, acc, id in con["fig"].execute(
            "select family,acc,min(identifier) from groups group by family,acc order by family,acc"
        ):
            x = parse(
                con["fig"]
                .execute("select body from data where dataset=?", (f + "/" + id,))
                .fetchone()[0]
            )
            r = (
                con["fig"]
                .execute(
                    "select acc_group,projected_group,reciprocal_group from groups where family=? and identifier=?",
                    (f, id),
                )
                .fetchone()
            )
            E = np.array(x["R"]) * (1 - 2 * np.array(x["anti"])[:, None, None])
            if f == "SPLG":
                E[:, 2, 2] = 1
            fields = "dimension star_size reciprocal_to_primitive primitive_to_reciprocal direct_acc_index reciprocal_group_index k_reciprocal_affine_24".split()
            atlas.append(
                dict(
                    family=f,
                    acc=acc,
                    E=np.unique(E, axis=0).tolist(),
                    names=x["labels"],
                    affine24=x["k_mag_affine_24"],
                    acc_group=r[0],
                    projected_group=r[1],
                    reciprocal_group=r[2],
                    **{k: x[k] for k in fields},
                )
            )
        assert len({v["acc"] for v in atlas if v["family"] == "SSG"}) == 73
        with ZipFile(dst, "x") as z:
            emit(z, "actions", atlas)
        print(len(atlas), dst.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    build(args.source, args.destination)
