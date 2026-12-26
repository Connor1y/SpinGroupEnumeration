"""Check that a wheel carries precisely the approved numeric and reference inputs."""

import argparse
from base64 import urlsafe_b64encode
import csv
import hashlib
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def check(path):
    expected = {}
    for row in (ROOT / "SHA256SUMS").read_text().splitlines():
        sha, file = row.split("  ", 1)
        expected[file] = sha
    with ZipFile(path) as package:
        files = package.namelist()
        if len(files) != len(set(files)):
            raise ValueError("Duplicate wheel members")
        (index,) = [f for f in files if f.endswith(".dist-info/RECORD")]
        prefix = index.rsplit("/", 1)[0]
        tracked = set()
        assets = set()
        for name, digest, size in csv.reader(package.read(index).decode().splitlines()):
            tracked.add(name)
            if name == index:
                continue
            b = package.read(name)
            sha = hashlib.sha256(b)
            actual = "sha256=" + urlsafe_b64encode(sha.digest()).decode().rstrip("=")
            if int(size) != len(b) or digest != actual:
                raise ValueError("Invalid RECORD hash for " + name)
            if name.startswith(
                ("spinenum/data/", "spinenum/reference/", prefix + "/licenses/")
            ):
                key = name.removeprefix(prefix + "/licenses/")
                if sha.hexdigest() != expected.get(key):
                    raise ValueError("Unrecognized resource " + name)
                assets.add(key)
            elif name.startswith("spinenum/") and name.endswith(
                (".py", ".c", ".cpp", ".gp")
            ):
                if b != (ROOT / name).read_bytes():
                    raise ValueError("Different source in wheel " + name)
            elif not name.startswith(prefix + "/"):
                raise ValueError("Unexpected wheel member " + name)
        if tracked != set(files) or assets != set(expected):
            raise ValueError("Incomplete wheel")
    print(
        f"Verified {len(files)} files, including {len(assets)} reference inputs and notices."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wheel", type=Path)
    check(p.parse_args().wheel)
