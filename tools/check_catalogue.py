"""Replay every formal group, operation frame and conventional generator lift."""

from collections import Counter
import argparse
import json
import time

import numpy as np

from spinenum import enumerate_groups, catalogue_info
from spinenum.sweep import FAMILIES
from spinenum.standards.catalogue import MAX_IK


def check(family=None, include_sites=True):
    started = time.monotonic()
    stats = Counter()
    peak = 0.0
    meta = catalogue_info()
    for f in [family] if family else list(FAMILIES):
        for g in enumerate_groups(f, max_ik=MAX_IK, wp=include_sites, bz=True):
            ops = g.operations
            if g.identifier is None or not g.release:
                raise ArithmeticError("Missing formal ID")
            stats[f] += 1
            stats["groups"] += 1
            stats["spatial_sections"] += ops.section_size
            stats["finite_operations"] += len(ops)
            stats["k_positions"] += len(g.k_labels)
            stats["path_segments"] += len(g.bz["path"])
            assert len(g.k_labels) == len(set(g.k_labels)) == len(g.bz["affine24"])
            if include_sites:
                stats["site_strata"] += len(g.wp["sites"])
                stats["positions"] += sum(g.wp["Multiplicity"])
            if any(i >= ops.section_size or i < 0 for i in g.generator_indices):
                raise ArithmeticError("Invalid generator " + g.identifier)
            stats["slots"] += len(g.generators)
            A = np.asarray(g.frames["primitive_to_conventional"])
            o = np.asarray(g.frames["origin_in_conventional"])
            B = np.asarray(g.frames["conventional_to_primitive"])
            if not np.allclose(A @ B, np.eye(len(A)), rtol=0, atol=1e-8):
                raise ArithmeticError("Invalid chart " + g.identifier)
            for slot in g.generators:
                i = slot["primitive_operation_index"]
                R = ops.R[i]
                s = np.asarray(slot["magnetic_shift"])
                if any(v and j not in ops.periodic_axes for j, v in enumerate(s)):
                    raise ArithmeticError("Nonperiodic displacement")
                actual = A @ (ops.t[i] + s) + o - A @ R @ B @ o
                diff = float(np.max(abs(actual - slot["conventional_translation"])))
                if diff > 1e-7:
                    raise ArithmeticError((f, g.identifier, i, diff))
                peak = max(peak, diff)
            if stats["groups"] % 25000 == 0:
                print(
                    f,
                    g.identifier,
                    stats["groups"],
                    round(time.monotonic() - started, 1),
                    flush=True,
                )
        if stats[f] != meta["counts"][f]:
            raise ArithmeticError(f)
    result = dict(
        counts=dict(stats),
        maximum_generator_error=peak,
        seconds=time.monotonic() - started,
    )
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family", choices=FAMILIES)
    p.add_argument("--skip-wp", action="store_true")
    args = p.parse_args()
    check(args.family, not args.skip_wp)
