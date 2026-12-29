"""Regular-action character proposals for finite quotients of all six families.
All characters are checked by the integral center-algebra test before use."""

import ctypes
import hashlib
import json
import os
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import sympy as sp

engine = Path(__file__).resolve().parent


def Z(x):
    return np.array(x, dtype=np.int64)


def key(x):
    return tuple(map(int, x.flat))


def digest(F):
    return hashlib.sha256(F.astype("<u2").tobytes()).hexdigest()


def gp(F):
    table = ",".join("Vecsmall(" + str(row) + ")" for row in (1 + F).tolist())
    command = (
        (engine / "characters.gp").read_text().rstrip()
        + ";\nexportchars(["
        + table
        + "]);\n"
    )
    r = subprocess.run(
        ["gp", "-fq", "-s", "256M"],
        capture_output=True,
        text=True,
        input=command,
        check=True,
    )
    if r.stderr.strip():
        raise RuntimeError(r.stderr)
    return json.loads(r.stdout)


@lru_cache(None)
def native_libraries():
    # The wheel runs without a compiler. The independent native replay
    # remains available explicitly for the audited range.
    if os.environ.get("SPINENUM_NATIVE") != "1":
        from .portable import certify_center, product_error

        return certify_center, product_error
    # Compile this checkout into an isolated directory. Never load a cached binary.
    with TemporaryDirectory(prefix="spinenum-") as folder:
        out = Path(folder)
        for compiler, source, library, standard in [
            (os.environ.get("CXX", "c++"), "centers.cpp", "center.so", "-std=c++17"),
            (os.environ.get("CC", "cc"), "check.c", "matrix.so", "-std=c11"),
        ]:
            subprocess.run(
                [
                    compiler,
                    standard,
                    "-O3",
                    "-fPIC",
                    "-shared",
                    str(engine / source),
                    "-o",
                    str(out / library),
                ],
                check=True,
            )
        integer = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
        double = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        validate = ctypes.CDLL(str(out / "center.so")).certify_center
        validate.argtypes = [ctypes.c_int64] * 3 + [integer] * 5
        validate.restype = None
        check = ctypes.CDLL(str(out / "matrix.so")).check
        check.argtypes = [ctypes.c_int, ctypes.c_int, integer, double]
        check.restype = ctypes.c_double
        return validate, check


@lru_cache(None)
def powers(e):
    poly = Z(sp.cyclotomic_poly(e, sp.Symbol("x"), polys=True).all_coeffs()[::-1])
    d = len(poly) - 1
    p = np.zeros((e, d), np.int64)
    p[0, 0] = 1
    for j in range(1, e):
        p[j, 1:] = p[j - 1, :-1]
        p[j] -= p[j - 1, -1] * poly[:-1]
        assert abs(p[j]).max() < 1000
    return p, poly


def certify(F, proposal, *, extended=False):
    n = len(F)
    e, ids, fs, tr = proposal
    assert 1 <= e <= n and n % e == 0
    poly = powers(e)[1]
    d = len(poly) - 1
    k = len(fs)
    C = Z(ids) - 1
    X = Z(tr)
    S = Z(fs)
    assert (C >= 0).all() and (C < k).all() and (abs(S) <= 1).all()
    assert C.shape == (n,) and X.shape == (k, k, d) and S.shape == (k,)
    assert extended or (
        n <= 576
        and e <= 200
        and k <= 120
        and d <= 32
        and abs(X).max() <= 32
        and abs(poly).max() <= 2
    ), (
        n,
        e,
        k,
        d,
    )
    if extended:
        from .portable import certify_center

        validate = certify_center
    else:
        validate = native_libraries()[0]
    validate(n, k, d, np.ascontiguousarray(F), C, X, S, poly)
    reps = np.unique(C, return_index=True)[1]
    dual = C[F.argmin(axis=1)[reps]]
    real = {}
    for j, x in enumerate(X):
        D = int(x[0, 0])
        if S[j] < 0:
            assert D >= 2
            continue
        if S[j] == 0:
            x = x + x[dual]
            D *= 2
        if D <= 3:
            real[key(x)] = x
    # One finite law can occur in multiple families. Preserve the certified
    # encounter order as well as the axial catalogue's elementwise ordering.
    encounter = Z(list(real.values()))
    elementwise = Z(sorted(real.values(), key=lambda v: key(v[C])))
    return e, C, encounter, elementwise, k
