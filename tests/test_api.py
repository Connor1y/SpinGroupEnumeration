"""Public release, operation, Wyckoff, reciprocal and electronic invariants."""

import tempfile
from pathlib import Path
import sqlite3
import unittest
from unittest.mock import patch

import numpy as np
import sympy as sp

from spinenum import (
    Database,
    build_database,
    catalogue_info,
    correspondence,
    enumerate_groups,
    get_group,
    CatalogueError,
)
from spinenum.api import SpinGroup
from spinenum.sweep import FAMILIES


class PublicAPI(unittest.TestCase):
    def test_filter_semantics(self):
        self.assertEqual(sum(catalogue_info()["counts"].values()), 299729)
        x = list(enumerate_groups("ssg", parent=1, max_ik=2))
        self.assertEqual(len(x), 9)
        self.assertEqual([v.ik for v in x], [1] * 3 + [2] * 6)
        self.assertTrue(all(g.wp is g.bz is g.rep is None for g in x))
        self.assertEqual(len(list(enumerate_groups("SSG", parent=60, ik=8))), 216)
        self.assertEqual(
            set(g.ik for g in enumerate_groups("SCG", ik=[2, 13])), {2, 13}
        )
        for params in [
            {},
            {"ik": 0},
            {"ik": True},
            {"ik": [2, 2]},
            {"max_ik": -1},
            {"ik": 1, "max_ik": 2},
            {"ik": 1, "kpoints": "Γ"},
            {"ik": 4.2},
        ]:
            with self.assertRaises(ValueError):
                enumerate_groups("SSG", **params)
        with self.assertRaisesRegex(ValueError, "parent"):
            enumerate_groups("SFG", parent=8, ik=2)

    def test_conflicting_legacy_numbers(self):
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            get_group("SSG", "2.1.6.4")
        self.assertEqual(
            get_group("SSG", "2.1.6.4", namespace="catalog").identifier, "2.1.6.3"
        )
        self.assertEqual(
            get_group("SSG", "2.1.6.4", namespace="identify-0.17.1").identifier,
            "2.1.6.5",
        )
        with self.assertRaises(KeyError):
            get_group("SSG", "2.1.6.4", namespace="primary")
        with self.assertRaises(CatalogueError):
            get_group("SSG", "60.1.13.1")
        self.assertEqual(get_group("SLG", "1.1.2.2.P2").spin_dimension, 2)
        self.assertEqual(get_group("SSG", "B060-08-00038").identifier, "60.1.8.73")
        self.assertEqual(get_group("SRG", "R1.1.8.1.P").family, "SRG")

    def test_frame_and_moments(self):
        for family, (D, p, _) in FAMILIES.items():
            g = next(enumerate_groups(family, parent=2, ik=2, wp=True, bz=True))
            o = g.operations
            self.assertEqual(g.dimensions, (D, p))
            self.assertEqual(len(o.periodic_axes), p)
            self.assertEqual(o.R.shape[-1], 3 if family == "SPLG" else D)
            self.assertEqual(o.U.shape[-1], 3)
            self.assertEqual(
                g.generator_indices,
                tuple(x["primitive_operation_index"] for x in g.generators),
            )
            for a in g.generators:
                np.testing.assert_allclose(
                    o.t[a["primitive_operation_index"]], a["primitive_translation"]
                )
            T = o.product
            np.testing.assert_allclose(o.U[:, None] @ o.U, o.U[T], atol=1e-8)
            np.testing.assert_array_equal(o.R[:, None] @ o.R, o.R[T])
            for site in g.wp["sites"]:
                self.assertEqual(site["mult"] * len(site["stabilizer"]), len(o))
                self.assertEqual(len(site["orbit"]), site["mult"])
                np.testing.assert_allclose(
                    site["projector"] @ site["basis"], site["basis"], atol=1e-8
                )
                if family == "SPLG":
                    self.assertFalse(site["Q"][2].any())
            for r in g.iter_representations(verify="all"):
                self.assertLess(r.error, 1e-7)
                self.assertEqual(r.h, int((~r.anti).sum()))

    def test_pbcn_little_groups(self):
        g = get_group("SSG", "60.1.8.73", wp=True, bz=True, rep="both", verify="all")
        self.assertEqual(g.ordinal, 38)
        self.assertEqual(len(g.operations), 64)
        self.assertEqual(g.wp["Multiplicity"], [64, 32, 32, 32])
        self.assertEqual(len(g.bz["path"]), 26)
        self.assertEqual(len(g.k_labels), 27)
        self.assertEqual(
            sum(
                len(r.representations) for item in g.rep.values() for r in item.values()
            ),
            390,
        )
        self.assertEqual(len(g.rep["Γ"]["single"].representations), 11)
        self.assertEqual(len(g.rep["Z"]["single"].representations), 8)
        r = g.rep["Γ"]["single"]
        self.assertEqual(r.h, 32)
        self.assertEqual(sum(len(c["members"]) for c in r.classes), r.h)
        self.assertEqual(sum(row.names is not None for row in r.unitary), 4)
        self.assertEqual(r.character_expression(5, 1), sp.sqrt(2))
        with self.assertRaises(ValueError):
            r.character_expression(1, r.h)
        r = g.rep["GP"]["double"]
        expr = r.character_expression(1, 1)
        self.assertEqual(len(expr.free_symbols), 1)
        value = expr.subs({s: float(r.k_magnetic[2]) for s in expr.free_symbols})
        self.assertLess(abs(complex(value) - r.characters[0, 1]), 1e-7)
        with self.assertRaises(ValueError):
            g.representation("GP", uvw=[0, 0, 0])
        with self.assertRaises(ValueError):
            g.representation("Γ", spin="wrong")

    def test_point_and_explicit_parameter(self):
        g = get_group("SSG", "60.1.8.73")
        a = g.representation("A", uvw=[0.19, 0, 0])
        b = g.representation([0.19, 0, 0.5])
        np.testing.assert_array_equal(a.operation_indices, b.operation_indices)
        np.testing.assert_allclose(a.omega, b.omega, atol=1e-9)
        match = np.abs(a.characters @ b.characters.conj().T).argmax(1)
        np.testing.assert_allclose(a.characters, b.characters[match], atol=1e-7)
        g = next(enumerate_groups("SFG", parent=2, ik=3))
        with self.assertRaises(ValueError):
            g.representation("Λ", uvw=0.5)
        with self.assertRaises(ValueError):
            g.representation([0.13, 0.25])
        self.assertAlmostEqual(g.representation("Λ", uvw=0.13).k_magnetic[0], 0.13)

    def test_convention_alias_no_leak(self):
        g = get_group("SSG", "60.1.8.73", bz=True)
        g.bz["names"][0] = "changed"
        g.frames["mag_to_symbol"][0][0] = 323
        other = get_group("SSG", "60.1.8.73", bz=True)
        self.assertTrue(other.bz["names"][0].startswith("Γ"))
        self.assertNotEqual(other.frames["mag_to_symbol"][0][0], 323)
        self.assertEqual(other.local_id, get_group("SSG", other.local_id).local_id)

    def test_correspondence(self):
        g = get_group("SPLG", "1.1.1.1.L")
        self.assertTrue(any(item["family"] == "SLG" for item in g.correspondences()))
        m = correspondence(1)
        self.assertEqual((m["source_family"], m["target_family"]), ("SPLG", "SLG"))
        self.assertEqual(m["source_to_target"], [0])
        with self.assertRaises(KeyError):
            correspondence(132518)


class Storage(unittest.TestCase):
    def test_interrupted_profile_and_later_enrichment(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.sqlite"
            opts = dict(parent=1, ik=1, rep="single", kpoints=["Γ"])
            run = SpinGroup.representation

            def interrupt(g, *args, **kwargs):
                if g.ordinal == 2:
                    raise InterruptedError
                return run(g, *args, **kwargs)

            with patch.object(SpinGroup, "representation", interrupt):
                with self.assertRaises(InterruptedError):
                    build_database(p, "SSG", **opts)
            with Database(p) as db:
                self.assertEqual(len(list(db.search())), 1)
            report = build_database(p, "SSG", **opts)
            self.assertEqual((report["groups"], report["new_tables"]), (3, 2))
            self.assertEqual(build_database(p, "SSG", **opts)["skipped"], 1)
            opts.update(rep="both", wp=True, bz=True)
            r = build_database(p, "SSG", **opts)
            self.assertEqual((r["new_groups"], r["new_tables"]), (0, 3))
            with Database(p) as db:
                row = next(db.search("SSG", spin_dimension=1))
                g = db.get_group("SSG", row["record_id"], rep=True)
                self.assertEqual(g.wp["Multiplicity"], [1])
                self.assertTrue(g.bz["names"][0].startswith("Γ"))
                z = db.representation("SSG", row["local_id"], "Gamma", "double")
                self.assertLess(z.check(), 1e-7)
                np.testing.assert_allclose(
                    z.characters, g.rep["Γ"]["double"].characters
                )
                with self.assertRaises(KeyError):
                    db.representation("SSG", row["local_id"], "Z")
            with self.assertRaises(ValueError):
                build_database(
                    p,
                    "SSG",
                    parent=1,
                    ik=1,
                    rep=True,
                    kpoints={"GP": [0.13, 0.21, 0.37]},
                )

    def test_other_database_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "unrelated.sqlite"
            c = sqlite3.connect(p)
            c.execute("create table other(id integer)")
            c.close()
            before = p.read_bytes()
            with self.assertRaises(CatalogueError):
                build_database(p, "SCG", ik=1)
            self.assertEqual(p.read_bytes(), before)
