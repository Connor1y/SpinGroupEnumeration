"""Command-line driver. Rebuild first, consult regression counts only after enumeration."""

import argparse
import csv
import gzip
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

if not __debug__:
    raise RuntimeError("Assertions are part of the verifier. Do not use -O.")
# Set numerical thread defaults before importing NumPy.
for key in (
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
):
    os.environ.setdefault(key, "1")

from .core.tables import Tables  # noqa: E402
from .periodic.distinct import audit  # noqa: E402
from .sweep import FAMILIES, census_rows  # noqa: E402

ROOT = Path(__file__).resolve().parent
COLS = "family D p parent ik raw collinear coplanar noncoplanar orbits".split()


def parse(args):
    p = argparse.ArgumentParser(
        description="Audit the frozen catalogue (1 ≤ i_k ≤ 12). To generate any index, use 'spinenum build --help'."
    )
    p.add_argument(
        "--family", choices=FAMILIES, help="By default, run all six families."
    )
    p.add_argument(
        "--parent", type=int, help="Parent in this family. Requires --family."
    )
    p.add_argument(
        "--ik", type=int, choices=range(1, 13), help="Restrict the translation index."
    )
    p.add_argument(
        "--gp",
        action="store_true",
        help="Compute all needed proposals afresh using PARI/GP.",
    )
    p.add_argument(
        "--save-tables",
        action="store_true",
        help="Export freshly computed proposals to the output directory.",
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="Compare counts and the exact ordered representative data with the frozen reference.",
    )
    p.add_argument(
        "--check-parents",
        action="store_true",
        help="Check pairwise inequivalence of all bulk and layer parent types.",
    )
    p.add_argument(
        "--matrices",
        action="store_true",
        help="Construct representative O(d) matrices and verify every ordered product.",
    )
    p.add_argument(
        "--representatives",
        action="store_true",
        help="Export exact orbit representatives as compressed JSON Lines.",
    )
    p.add_argument(
        "--output",
        type=Path,
        help="New directory for this run. Defaults to a unique subdirectory of build/.",
    )
    a = p.parse_args(args)
    if a.parent is not None and (
        not a.family or not 1 <= a.parent <= FAMILIES[a.family][2]
    ):
        p.error("--parent needs a family and a parent number in that family")
    if a.save_tables and not a.gp:
        p.error("--save-tables requires --gp")
    if a.output is not None and a.output.exists():
        p.error("Output already exists. Use a new path.")
    return a


def compare(rows, fingerprints):
    # Called only after all requested rows and optional matrices have been generated.
    expected = {}
    with (ROOT / "reference/counts.csv").open(newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == COLS
        for r in reader:
            key = r["family"], int(r["parent"]), int(r["ik"])
            assert key not in expected
            expected[key] = [r[k] for k in COLS]
    assert len(expected) == 12 * sum(a[2] for a in FAMILIES.values())
    for key, result in rows.items():
        actual = [str(result[k]) for k in COLS]
        if expected.get(key) != actual:
            raise ValueError((key, expected.get(key), actual))
    saved = {}
    for line in (ROOT / "reference/profiles.sha256").read_text().splitlines():
        digest, label = line.split()
        family, parent, n = label.split("/")
        key = (family, int(parent), int(n))
        assert key not in saved
        saved[key] = digest
    assert saved.keys() == expected.keys() and fingerprints.keys() == rows.keys()
    for key, digest in fingerprints.items():
        if digest != saved[key]:
            raise ValueError(
                f"Counts matched but the ordered representative data changed for {key}. Inspect the coordinate frame and ordering before using any labels."
            )
    return len(rows)


def run(args=None):
    a = parse(args)
    out = a.output or Path("build") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True, exist_ok=False)
    selected = [a.family] if a.family else list(FAMILIES)
    indices = [a.ik] if a.ik else list(range(1, 13))
    order = {
        (f, g, n): i
        for i, (f, g, n) in enumerate(
            (f, g, n)
            for f in selected
            for g in ([a.parent] if a.parent else range(1, FAMILIES[f][2] + 1))
            for n in indices
        )
    }
    start = time.monotonic()
    tables = Tables(fresh=a.gp)
    rows = {}
    fingerprints = {}
    totals = defaultdict(Counter)
    stats = defaultdict(Counter)
    worst = defaultdict(float)
    report = {
        "selection": {"families": selected, "parent": a.parent, "indices": indices},
        "backend": "gp" if a.gp else "certified proposals",
    }
    if a.check_parents:
        report["parent_tests"] = {mode: audit(mode) for mode in ("bulk", "film")}
    with ExitStack() as stack:
        if a.representatives:
            f = stack.enter_context((out / "orbits.jsonl.gz").open("xb"))
            sink = stack.enter_context(
                gzip.GzipFile(
                    filename="", mode="wb", fileobj=f, mtime=0, compresslevel=4
                )
            )
        for counts, spatial, blocks in census_rows(selected, a.parent, indices, tables):
            family, g, n = counts["family"], counts["parent"], counts["ik"]
            k = family, g, n
            assert k in order and k not in rows
            rows[k] = counts
            totals[family].update({field: counts[field] for field in COLS[5:]})
            if a.matrices:
                for b in blocks:
                    elements, pairs, res = b.check_actions(n)
                    stats[family].update(operations=elements, ordered_products=pairs)
                    worst[family] = max(float(res), worst[family])
            if a.representatives or a.check:
                row = {**counts, **spatial, "blocks": [b.export() for b in blocks]}
                if a.check:
                    canonical = json.dumps(
                        row, sort_keys=True, separators=(",", ":")
                    ).encode("ascii")
                    fingerprints[k] = hashlib.sha256(canonical).hexdigest()
            if a.representatives:
                sink.write(
                    (
                        json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                        + "\n"
                    ).encode()
                )
            if len(rows) % 240 == 0:
                print(
                    f"{len(rows):,}/{len(order):,} indices done in {time.monotonic() - start:.1f} s",
                    flush=True,
                )
    if rows.keys() != order.keys():
        raise RuntimeError("Incomplete run")
    with (out / "counts.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows[key] for key in order)
    report["families"] = dict(totals)
    report["profile_rows"] = len(rows)
    report["records"] = sum(v["orbits"] for v in totals.values())
    report["character_verification"] = dict(tables.stats)
    report["native_orbits_checked"] = sum(
        totals[f]["orbits"] for f in ("SFG", "SCG") if f in totals
    )
    if a.matrices:
        report["matrix_checks"] = {
            f: {**stats[f], "max_error": worst[f]} for f in selected
        }
    if a.save_tables:
        tables.save(out / "proposals.tsv.gz")
    if a.check:
        report["reference_rows_checked"] = compare(rows, fingerprints)
    report["sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(out.iterdir())
        if p.is_file()
    }
    report["seconds"] = round(time.monotonic() - start, 3)
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Family  candidates   collinear   coplanar  noncoplanar   orbits")
    for f in selected:
        print(f.ljust(7), *(f"{totals[f][name]:>10,d}" for name in COLS[5:]))
    print(
        f"{len(rows):,} parent/index rows, {report['records']:,} family records in {report['seconds']} s"
    )
    if a.check:
        print(
            f"Verified counts and exact representative data for {len(rows):,} parent/index rows."
        )
    print(f"Results in {out}")
    return report


def build(args):
    from .database import build_database

    p = argparse.ArgumentParser(
        prog="spinenum build",
        description="Build or extend a local database at any positive translation index.",
    )
    p.add_argument(
        "file", type=Path, help="SQLite path. Existing completed work is reused."
    )
    p.add_argument("--family", required=True, choices=FAMILIES, type=str.upper)
    p.add_argument(
        "--parent", type=int, help="Omit to process all parents of this family"
    )
    period = p.add_mutually_exclusive_group(required=True)
    period.add_argument("--ik", nargs="+", type=int, help="One or more exact indices")
    period.add_argument(
        "--max-ik", type=int, help="Inclusive upper bound, starting at 1"
    )
    p.add_argument(
        "--wp",
        action="store_true",
        help="Include Wyckoff orbits and moment constraints",
    )
    p.add_argument(
        "--bz", action="store_true", help="Include reciprocal space and path data"
    )
    p.add_argument("--rep", choices=("single", "double", "both"), default=False)
    p.add_argument(
        "--kpoints", nargs="+", help="Limit representations to these k labels"
    )
    p.add_argument("--verify", choices=("generators", "all"), default="generators")
    a = p.parse_args(args)

    def status(x):
        print(json.dumps(x, ensure_ascii=False), flush=True)

    try:
        result = build_database(
            a.file,
            a.family,
            parent=a.parent,
            ik=a.ik,
            max_ik=a.max_ik,
            wp=a.wp,
            bz=a.bz,
            rep=a.rep,
            kpoints=a.kpoints,
            verify=a.verify,
            progress=status,
        )
    except ValueError as exc:
        p.error(str(exc))
    status(result)


def main():
    if sys.argv[1:2] == ["build"]:
        build(sys.argv[2:])
        return
    run(sys.argv[1:])


if __name__ == "__main__":
    main()
