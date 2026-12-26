"""Tests outside the numbered release, including independent quotient calculations."""

import io
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
import unittest
import numpy as np

from spinenum import (
    Database,
    build_database,
    enumerate_groups,
    get_group,
    CatalogueError,
)
from spinenum.extension import components, spatial
from spinenum.sweep import FAMILIES
from tools.check_extension import validate


class Extension(unittest.TestCase):
    def test_overlap_and_new_indices(self):
        # A scalar parent, a centered monoclinic parent, a nonsymmorphic
        # orthorhombic parent and lower-dimensional embeddings.
        cases = [
            ("SSG", 1, [9, 14]),
            ("SSG", 5, [12]),
            ("SSG", 60, [13]),
            ("SLG", 7, [14]),
            ("SPLG", 4, [13]),
            ("SRG", 7, [13]),
            ("SFG", 5, [13]),
            ("SCG", 2, [13]),
        ]
        for f, g, ns in cases:
            with self.subTest(family=f, parent=g), redirect_stdout(io.StringIO()):
                s = validate(f, g, ns)
                self.assertEqual(s["profiles"], len(ns))
                self.assertGreater(s["groups"], 0)

    def test_mixed_translation_image(self):
        records = list(enumerate_groups("SSG", parent=1, ik=12))
        self.assertEqual(len(records), 4)
        z = list(enumerate_groups("SSG", parent=1, ik=16))
        # A twofold complement can be independent of a planar order-eight weight.
        self.assertEqual(len(z), 4)
        group = next(g for g in z if 2 in g.extension.k)
        self.assertEqual(group.spin_dimension, 3)
        self.assertEqual(np.prod(group.H.diagonal()), 16)
        self.assertEqual(len(group.kernel), 1)
        self.assertEqual(group.H.diagonal().tolist(), [2, 1, 8])
        self.assertEqual(group.group_type, "k")

    def test_all_families_unpublished(self):
        for f in FAMILIES:
            g = next(
                enumerate_groups(
                    f, parent=2, ik=13, wp=True, bz=True, rep=True, kpoints=["Γ"]
                )
            )
            self.assertIsNone(g.identifier)
            self.assertIsNone(g.record_id)
            self.assertIsNone(g.symbol)
            self.assertTrue(g.bz["matched"])
            self.assertEqual(g.local_id, get_group(f, g.local_id).local_id)
            with self.assertRaises(CatalogueError):
                g.correspondences()
            for sector in ("single", "double"):
                self.assertLess(g.rep["Γ"][sector].check(), 1e-7)
            ops = g.operations
            T = ops.product
            np.testing.assert_allclose(ops.U[:, None] @ ops.U, ops.U[T], atol=1e-8)
            np.testing.assert_array_equal(ops.R[:, None] @ ops.R, ops.R[T])
            t = ops.t[:, None] + (ops.R @ ops.t.T).transpose(0, 2, 1) - ops.t[T]
            np.testing.assert_allclose(t, np.rint(t), atol=1e-8)
            self.assertTrue(
                all(s["mult"] * len(s["stabilizer"]) == len(ops) for s in g.wp["sites"])
            )

    def test_bulk_template_at_13(self):
        g = get_group("SSG", "ext1/SSG/60/13/1", bz=True)
        self.assertEqual(g.bz["acc"], "mmmP")
        self.assertEqual((len(g.k_labels), len(g.bz["path"])), (27, 26))
        for label in ("Γ", "Z", "GP"):
            for sector in ("double", "single"):
                a = g.representation(label, sector, verify="all")
                self.assertLess(a.error, 1e-6)

    def test_large_index_and_valid_empty_profiles(self):
        g = next(enumerate_groups("SSG", parent=1, ik=1000, wp=True, bz=True))
        self.assertEqual(g.wp["Multiplicity"], [1000])
        self.assertEqual(g.operations.section_size, 1000)
        self.assertTrue(g.bz["matched"])
        # Products are computed on demand without constructing the full table.
        j = np.array([0, 1, 17, 999])
        expected = g.operations.U[g.operations.products(j, 1)]
        np.testing.assert_allclose(
            g.operations.U[j] @ g.operations.U[1], expected, atol=1e-9
        )
        self.assertEqual(list(components(spatial("SSG", 230), 13)), [])
        self.assertEqual(list(enumerate_groups("SSG", parent=230, ik=13)), [])

    def test_extension_cache(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "extended.sqlite"
            result = build_database(
                p, "SCG", ik=13, parent=2, bz=True, rep="double", kpoints=["Z"]
            )
            self.assertEqual(result["groups"], 18)
            with Database(p) as db:
                entry = next(db.search("SCG", ik=13, parent=2))
                self.assertIsNone(entry["identifier"])
                g = db.get_group("SCG", entry["local_id"], rep=True)
                self.assertIn("Z", g.rep)
                a = g.rep["Z"]["double"]
                self.assertLess(a.check(), 1e-7)
                b = g.representation("Z")
                np.testing.assert_allclose(a.characters, b.characters, atol=1e-7)
