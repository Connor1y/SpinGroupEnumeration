"""Certified lifts for ordered symbol slots without modifying the Bloch section.

A symbol offset may have been reduced in *parent* coordinates. For each
magnetic coset, find all conventional copies whose written offsets agree
with that annotation in the symbol lattice. Prefer the explicitly written
offset when it is an actual lift. Break equivalences by the same enumeration
of centering cosets used by the serving UI. Reject a slot with no proof.
"""

from functools import lru_cache
import numpy as np


@lru_cache(8192)
def centering(matrix):
    P = np.array(matrix).reshape(3, 3)
    n = abs(round(np.linalg.det(P)))
    if not 1 <= n <= 5000:
        raise ArithmeticError("Singular or unsupported conventional chart")
    generators = np.rint(np.linalg.inv(P).T * n).astype(int)
    reps = [(np.zeros(3, int), np.zeros(3, int))]
    seen = {(0, 0, 0)}
    for step, res in reps:
        for j, h in enumerate(generators):
            r = (res + h) % n
            key = tuple(r)
            if key not in seen:
                seen.add(key)
                v = step.copy()
                v[j] += 1
                reps.append((v, r))
    if len(reps) != n:
        raise ArithmeticError("Incomplete centering lattice")
    return np.stack([v for v, _ in reps])


def compute(R, t, frame, annotation, rank):
    A, P, o, periods = (
        np.asarray(frame[k])
        for k in (
            "primitive_to_conventional",
            "conventional_to_primitive",
            "origin_in_conventional",
            "conventional_steps",
        )
    )
    n = centering(tuple(P.ravel()))
    section = t @ A.T + o - (A @ R @ P) @ o
    symbol = section * periods
    cand = section[:, None, :] + (n @ A.T)[None]
    delta = cand - annotation[:, None, :] / periods
    turns = np.rint(delta)
    if rank == 2:
        turns[..., 2] = 0
        if n[:, 2].any():
            raise ArithmeticError("Open height translated")
    error = abs((delta - turns) * periods)
    # The written symbol may suppress integer *parent* shifts. Check equality
    # in the parent chart as well as equality of the actual magnetic lifts.
    exact = np.max(error, axis=2) < 1e-7
    relative = delta * periods
    residual = relative - np.rint(relative)
    if rank == 2:
        residual[..., 2] = relative[..., 2]
    valid = np.max(abs(residual), axis=2) < 1e-7
    if not np.all(np.any(valid, axis=1)):
        raise ArithmeticError(
            "A generator has no representative with the written offset"
        )
    direct = exact.any(axis=1)
    which = np.argmax(np.where(direct[:, None], exact, valid), axis=1)
    target = cand[np.arange(len(t)), which]
    shift = np.floor(target + 1e-8).astype(int)
    shift[:, rank:] = 0
    C = target - shift
    written = C * periods
    Aint = n[which] - shift @ P.T
    if np.max(abs(Aint - np.rint(Aint)), initial=0) > 1e-7:
        raise ArithmeticError("Nonintegral magnetic translation")
    integer = Aint.round().astype(int)
    if integer[:, rank:].any():
        raise ArithmeticError("Nonperiodic carry")
    return symbol, C, written, integer, which, direct


def slots(R, t, frame, ix, annotations, rank):
    if not len(ix):
        return []
    a = np.asarray(annotations)
    ids = np.asarray(ix, dtype=int)
    b = np.asarray(t)[ids]
    unwrapped, C, v, n, which, direct = compute(np.asarray(R)[ids], b, frame, a, rank)
    return [
        dict(
            slot_zero_based=j,
            primitive_operation_index=int(idx),
            primitive_translation=b[j].tolist(),
            symbol_section_translation=unwrapped[j].tolist(),
            annotation=a[j].tolist(),
            conventional_translation=C[j].tolist(),
            conventional_copy_zero_based=int(which[j]),
            magnetic_shift=n[j].tolist(),
            symbol_lift_for_conventional_copy=v[j].tolist(),
            annotation_matches_magnetic_lift=bool(direct[j]),
        )
        for j, idx in enumerate(ids)
    ]
