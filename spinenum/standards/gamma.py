"""Conservative conventional names for ordinary single-valued Γ rows."""

from functools import lru_cache
import numpy as np

from .catalogue import reference


def _complex(x):
    if isinstance(x, list):
        return (x[0] + 1j * x[1] * np.sqrt(3)) / 2
    if isinstance(x, str):
        return {"i": 1j, "-i": -1j}[x]
    return complex(x)


def _invariant(R):
    return round(np.linalg.det(R)), round(np.trace(R))


@lru_cache(256)
def _map(keys):
    tables = reference("gamma")
    size = len(set(keys))
    for table in tables:
        if len(table["cols"]) == size and all(key in table["cols"] for key in keys):
            return table, [table["cols"][key] for key in keys]

    # Only these settings have unambiguous conjugacy classes from (det,tr).
    def inv(key):
        return _invariant(np.array([int(i) - 1 for i in key]).reshape(3, 3))

    candidates = []
    for t in tables:
        if t["sg"] not in (3, 6, 10, 149, 156, 162) or len(t["cols"]) != size:
            continue
        lookup = {}
        for key, v in t["cols"].items():
            it = inv(key)
            if it in lookup and lookup[it] != v:
                raise ArithmeticError("Ambiguous point-group classes")
            lookup[it] = v
        columns = [lookup.get(inv(k)) for k in keys]
        if None not in columns and len(set(columns)) == len(lookup):
            candidates.append((t, columns))
    return candidates[0] if len(candidates) == 1 else (None, None)


def conventional(group, R, characters):
    """Use the whole unitary subgroup, including every lift of a spatial operation."""
    none = [None] * len(characters)
    if group.frames is None:
        return none
    A = np.asarray(group.frames["mag_to_symbol"], float)
    D = R.shape[-1]
    if A.shape != (D, D):
        return none
    ops = A @ R @ np.linalg.inv(A)
    if D < 3:
        full = np.tile(np.eye(3), (len(ops), 1, 1))
        full[:, :D, :D] = ops
        ops = full
    if np.max(abs(ops - np.rint(ops))) > 1e-7 or np.max(abs(ops)) >= 1.5:
        return none
    keys = tuple("".join(map(str, x.ravel())) for x in np.rint(ops).astype(int) + 1)
    table, cols = _map(keys)
    if table is None:
        return none
    known = np.array([[_complex(x) for x in r[3]] for r in table["rows"]])[:, cols]
    out = []
    for ch in characters:
        idx = np.flatnonzero(np.max(abs(known - ch), axis=1) <= 2e-7)
        if len(idx) != 1:
            out.append(None)
        else:
            a, b, c = table["rows"][idx[0]][:3]
            out.append(
                dict(point_group=table["hm"], BC="GM" + a, Mulliken=b, CDML="GM" + c)
            )
    values = [x["BC"] for x in out if x is not None]
    return out if len(set(values)) == len(values) else none
