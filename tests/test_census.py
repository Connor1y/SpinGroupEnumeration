"""Small regressions that distinguish plausible but incorrect equivalence rules."""

import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from functools import lru_cache
from pathlib import Path

import numpy as np

from spinenum.__main__ import compare, parse, run
from spinenum.core.characters import powers
from spinenum.core.tables import Tables
from spinenum.pbcn import check as pbcn
from spinenum.periodic.affine import IDENTITY, Parent, from_inputs, generators
from spinenum.periodic.enumerate import enumerate_index, lattices
from spinenum.periodic.orbits import hnf
from spinenum.sweep import census_rows


@lru_cache(None)
def tables():
    return Tables()


def profile(family, g, n):
    (item,) = census_rows([family], g, [n], tables())
    return item


class EnumerationTests(unittest.TestCase):
    def test_inversion_needs_both_basis_and_origin(self):
        g = Parent(from_inputs("bulk")[1])
        self.assertEqual(g.g, 2)
        changes = list(generators(g))
        # In this symmorphic setting all linear changes have a zero-origin lift.
        bases = [
            (a, p, np.zeros_like(c), np.zeros(3, dtype=int), 1)
            for a, p, c, s, d in changes
            if not np.array_equal(a, IDENTITY)
        ]
        shifts = [x for x in changes if np.array_equal(x[0], IDENTITY)]
        result = []
        for selected in ([], shifts, bases, bases + shifts):
            _, reps, raw = enumerate_index(g, 2, selected, tables())
            self.assertEqual(raw[1], 14)
            result.append(sum(rep[2] == 1 for rep in reps))
        self.assertEqual(result, [14, 7, 2, 1])

    def test_threefold_does_not_admit_arbitrary_translation_automorphisms(self):
        _, _, blocks = profile("SSG", 143, 8)
        (b,) = [v for v in blocks if np.array_equal(v.H, np.diag([1, 1, 8]))]
        # T -> T^3 is an automorphism of the finite C8 quotient, but does not
        # lift to a unimodular change on its distinguished one-dimensional axis.
        P = powers(b.e)[0]
        self.assertEqual(b.e % 8, 0)
        match = []
        for w in (1, 3):
            phase = np.arange(len(b.T)) % 8 * (w * b.e // 8)
            expected = P[0] + P[phase % b.e] + P[-phase % b.e]
            found = [
                rep
                for rep in b.rows
                if rep["it"] == 1
                and rep["d"] == 3
                and np.array_equal(b.chars[rep["parts"]].sum(0)[b.classes], expected)
            ]
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0]["orbit_size"], 1)
            match.append(found[0]["parts"])
        self.assertNotEqual(*match)

    def test_pbcn_ordered_reference_and_product(self):
        g = Parent(from_inputs("bulk")[59])
        self.assertEqual(len(hnf(3, 8)[0]), 155)
        self.assertEqual(len(lattices(g, 8)), 37)
        row, _, bs = profile("SSG", 60, 8)
        self.assertEqual((row["raw"], row["orbits"]), (216, 216))
        self.assertEqual(
            [b.H.diagonal().tolist() for b in bs if b.rows],
            [[1, 1, 8], [1, 8, 1], [8, 1, 1]],
        )
        values = [b.check_actions(8) for b in bs]
        self.assertEqual(sum(v[1] for v in values), 216 * 64**2)
        self.assertLess(max(v[2] for v in values), 1e-9)
        total, example = pbcn(tables())
        self.assertEqual(total, 216)
        ordered = [rep for b in bs for rep in b.rows]
        self.assertEqual(ordered[37], example)

    def test_six_families_and_native_dimensions(self):
        for family, g, D, p, count in [
            ("SSG", 60, 3, 3, 216),
            ("SLG", 37, 3, 2, 204),
            ("SPLG", 6, 2, 2, 54),
            ("SRG", 24, 3, 1, 24),
            ("SFG", 7, 2, 1, 20),
            ("SCG", 2, 1, 1, 8),
        ]:
            with self.subTest(family=family):
                summary, geo, blocks = profile(family, g, 8)
                self.assertEqual(
                    (summary["D"], summary["p"], summary["orbits"]), (D, p, count)
                )
                self.assertEqual(np.shape(geo["R"])[1:], (D, D))
                self.assertEqual(
                    geo["periodic_axes"], [2] if family == "SRG" else list(range(p))
                )
                for b in blocks:
                    for rep in b.rows:
                        self.assertEqual([x for x in rep["kernel"] if x < 8], [0])
                        self.assertEqual(8 * rep["it"] * len(rep["kernel"]), len(b.T))

    def test_normal_action_selects_plane_parents(self):
        layers = [Parent(x) for x in from_inputs("film")]
        self.assertEqual(sorted(g.plane for g in layers if g.plane), list(range(1, 18)))
        self.assertTrue(any(np.any(g.R[:, 2, 2] < 0) for g in layers if not g.plane))
        for g in layers:
            self.assertEqual(bool(g.plane), bool((g.R[:, 2, 2] == 1).all()))

    @unittest.skipUnless(shutil.which("gp"), "PARI/GP not installed")
    def test_gp_regenerates_without_proposal_inputs(self):
        for f, g, k in [("SSG", 60, 2), ("SFG", 7, 3)]:
            (a,) = census_rows([f], g, [k], Tables(fresh=True))
            b = profile(f, g, k)
            self.assertEqual(a[:2], b[:2])
            self.assertEqual([x.export() for x in a[2]], [x.export() for x in b[2]])

    def test_reference_detects_reordered_output_even_when_counts_match(self):
        r, _, _ = profile("SSG", 1, 1)
        with self.assertRaisesRegex(ValueError, "ordered representative"):
            compare({("SSG", 1, 1): r}, {("SSG", 1, 1): "0" * 64})

    def test_cli_limits_and_output_isolation(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "results"
            command = [
                "--family",
                "SCG",
                "--parent",
                "2",
                "--ik",
                "8",
                "--check",
                "--output",
                str(path),
            ]
            with redirect_stdout(io.StringIO()):
                info = run(command)
            self.assertEqual(info["native_orbits_checked"], 8)
            self.assertEqual(
                json.loads((path / "summary.json").read_text())["records"], 8
            )
            for args in (
                command,
                ["--parent", "5"],
                ["--family", "SCG", "--parent", "3"],
                ["--ik", "13"],
            ):
                with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                    parse(args)


if __name__ == "__main__":
    unittest.main()
