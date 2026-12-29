"""Check pinned inputs separately from the numerical tests."""

import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Inputs(unittest.TestCase):
    def test_assets(self):
        entries = {}
        for line in (ROOT / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split("  ", 1)
            self.assertNotIn(name, entries)
            entries[name] = digest
        names = {
            p.relative_to(ROOT).as_posix()
            for folder in ["spinenum/data", "spinenum/reference", "licenses"]
            for p in (ROOT / folder).rglob("*")
            if p.is_file() and not p.name.startswith(".")
        }
        self.assertEqual(set(entries), names)
        for name, digest in entries.items():
            p = ROOT / name
            self.assertFalse(p.is_symlink())
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), digest, name)

    def test_only_ordinary_parents(self):
        for mode, count in [("bulk", 230), ("film", 80)]:
            values = json.loads(
                (ROOT / "spinenum/data/parents" / f"{mode}.json").read_bytes()
            )
            self.assertEqual([v["n"] for v in values], list(range(1, count + 1)))
            permitted = {"rank", "n", "P", "R", "T", "U"}
            if mode == "bulk":
                permitted.update({"conv_R", "conv_T", "hall", "hm"})
            self.assertTrue(all(set(v) == permitted for v in values))
