"""Pack versioned cross-family witnesses and collision-safe alias lookups."""

from collections import defaultdict
from contextlib import closing
from pathlib import Path
import argparse
import sqlite3
from zipfile import ZipFile

from .build_catalogue import emit, parse, sha, verify


def db(src, name):
    return closing(
        sqlite3.connect(
            (src / name).resolve().as_uri() + "?mode=ro&immutable=1", uri=True
        )
    )


def build(src, dst):
    manifest = verify(src)
    if sha(src / "links.sqlite") != manifest["files"]["links.sqlite"]:
        raise ValueError("Wrong correspondence release")
    with ZipFile(dst, "x") as z:
        with db(src, "db/registry.sqlite") as c:
            aliases = defaultdict(dict)
            for f, ns, label, a in c.execute(
                "select * from alias order by family,namespace,label"
            ):
                g = int(label.split(".")[0].lstrip("RFC"))
                aliases[f, ns, g][label] = a
            for (f, ns, g), mapping in sorted(aliases.items()):
                emit(z, f"aliases/{f}/{ns}/{g}", mapping)
        with db(src, "links.sqlite") as c:
            index = defaultdict(lambda: defaultdict(list))
            pairs = set()
            chunk = []
            for i, f, a, g, b, kind, blob in c.execute(
                "select * from edges order by id"
            ):
                row = parse(blob)
                assert (f + ":" + g, a, b, kind) == (
                    row["pair"],
                    row["a"],
                    row["b"],
                    row["kind"],
                )
                assert len(chunk) == (i - 1) % 256
                chunk.append(row)
                index[f, int(a.split(".")[0])][a].append(i)
                index[g, int(b.split(".")[0])][b].append(i)
                pairs.add((f, a, g, b))
                if len(chunk) == 256:
                    emit(z, f"maps/{(i - 1) // 256}", chunk)
                    chunk = []
            if chunk:
                emit(z, f"maps/{(i - 1) // 256}", chunk)
            for (f, g), lookup in sorted(index.items()):
                emit(z, f"nodes/{f}/{g}", lookup)
            assert (i, len(pairs)) == (132517, 122728)
            emit(z, "counts", dict(pairs=len(pairs), paths=i))
            print(len(pairs), i)
    print(dst.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    a = p.parse_args()
    build(a.source, a.destination)
