"""Projective irreps and magnetic corepresentations from the regular action.

No precomputed electronic matrices are read. Degeneracy and inversion tests
are repeated on each attempted decomposition before accepting a result.
"""

import math
from functools import lru_cache

import numpy as np
import scipy.linalg as sla


def peak(x):
    return np.max(np.abs(x))


def rand(rng, shape):
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


@lru_cache(48)
def group(nh, tb):
    """Generators and inverse left translations in unitary-first order."""
    n = math.isqrt(len(tb) // 4)
    T = np.frombuffer(tb, "<i4").reshape(n, n)
    assert np.array_equal(T[0], np.arange(n)) and np.array_equal(T[:, 0], np.arange(n))
    gs = []
    known = {0}
    for y in range(1, n):
        if y in known:
            continue
        gs.append(y)
        stack = sorted(known)
        while stack:
            b = stack.pop()
            for a in gs:
                z = int(T[a, b])
                if z not in known:
                    known.add(z)
                    stack.append(z)
    inv = np.argmin(T, axis=1)
    assert np.array_equal(T[inv], np.argsort(T, axis=1))
    return T, np.array(gs or [0]), T[inv], np.arange(n) >= nh


def _decompose(nh, tb, w, seed):
    prepare = group if len(w) <= 256 else group.__wrapped__
    T, g, inv, anti = prepare(nh, tb)
    n = len(T)
    rng = np.random.default_rng(371309 + seed * 1000000)
    assert T.shape == w.shape and n in (nh, 2 * nh)
    hi = np.arange(nh)
    a = T[:nh, :nh]
    v = w[:nh, :nh]
    # A generic Hermitian right convolution commutes with the twisted
    # left regular action. Each eigenspace selects a copy of a unitary irrep.
    X = np.empty((nh, nh), complex)
    X[a, hi[:, None]] = v * rand(rng, nh)[None, :]
    e, U = np.linalg.eigh((X + X.conj().T) / np.sqrt(nh))
    cuts = np.r_[0, np.flatnonzero(np.diff(e) > 1e-7) + 1, nh]
    buckets = {}
    for j, h in zip(cuts[:-1], cuts[1:]):
        buckets.setdefault(h - j, []).append(j)
    blocks = []
    chars = []
    for d, starts in buckets.items():
        m = len(starts)
        V = U[:, np.array(starts)[:, None] + np.arange(d)].transpose(1, 0, 2)
        # Select d independent rows for the equivariance L(g)V=VD(g)
        if d == 1:
            A = v[hi, inv[:nh, 0]]
            D = A[None, :, None, None] * V[:, inv[:nh, 0], None, :] / V[:, 0:1, None, :]
        else:
            K = np.stack(
                [
                    sla.qr(x.T, pivoting=True, mode="r", check_finite=False)[1][:d]
                    for x in V
                ]
            )
            idx = inv[:nh, K].transpose(1, 0, 2)
            B = np.arange(m)
            D = np.linalg.inv(V[B[:, None], K])[:, None] @ (
                v[hi[:, None], idx][:, :, :, None] * V[B[:, None, None], idx, :]
            )
        tr = D.trace(axis1=2, axis2=3)
        ov = tr.conj() @ tr.T / nh
        assert peak(ov - np.rint(ov.real)) < 1e-7
        eq = ov.real > 0.5
        ix = np.flatnonzero(~np.tril(eq, -1).any(1))
        assert len(ix) * d == m and (eq.sum(1) == d).all()
        blocks.extend(D[ix])
        chars.extend(tr[ix])
    ch = np.array(chars)
    assert sum(len(x[0]) ** 2 for x in blocks) == nh
    assert peak(ch.conj() @ ch.T / nh - np.eye(len(ch))) < 1e-6
    out = []
    types = []
    restrictions = []
    if n == nh:
        restrictions = [(i,) for i in range(len(blocks))]
        out = blocks
        types = ["U"] * len(out)
    else:
        ai = np.arange(nh, n)
        a = nh
        L = inv[a, T[:nh, a]]
        tr2 = ch[:, L].conj() * (w[:nh, a] / w[a, L])
        ov = tr2 @ ch.conj().T / nh
        partner = ov.real.argmax(1)
        assert peak(ov - np.eye(len(ch))[partner]) < 1e-6 and np.array_equal(
            partner[partner], np.arange(len(ch))
        )
        # Wigner indicator for the semilinear extension, including omega.
        indic = ch[:, T[ai, ai]] @ w[ai, ai] / nh
        assert peak(indic - indic.real.round()) < 1e-6
        for i, D in enumerate(blocks):
            j = partner[i]
            r = int(round(indic[i].real))
            if i != j:
                assert r == 0
            else:
                assert abs(r) == 1
            if j < i:
                continue
            d = D.shape[1]
            C = np.zeros((n, 2 * d, 2 * d), complex)
            C[:nh, :d, :d] = D
            C[:nh, d:, d:] = (w[:nh, a] / w[a, L])[:, None, None] * D[L].conj()
            J = np.zeros((2 * d, 2 * d), complex)
            J[d:, :d] = np.eye(d)
            J[:d, d:] = w[a, a] * D[T[a, a]]
            C[T[a, :nh]] = (J @ C[:nh].conj()) / w[a, :nh, None, None]
            if r == 1:
                if d == 1:
                    assert abs(J[0, 1] - 1) < 1e-6
                    # in this gauge the two scalar copies are equivalent by conjugation
                    C = C[:, :1, :1] + C[:, :1, 1:]
                else:
                    Y = rand(rng, (2 * d, 2 * d))
                    Y += Y.conj().T
                    P = (
                        C
                        @ np.where(anti[:, None, None], Y.conj(), Y)
                        @ C.conj().transpose(0, 2, 1)
                    ).mean(0)
                    e, Z = np.linalg.eigh(P)
                    assert e[d] - e[d - 1] > 1e-7
                    Z = Z[:, :d]
                    C = Z.conj().T @ C @ np.where(anti[:, None, None], Z.conj(), Z)
            restrictions.append((i,) if i == j else (i, int(j)))
            out.append(C)
            types.append({1: "a", -1: "b", 0: "c"}[r])
    by = {}
    for i, D in enumerate(out):
        by.setdefault(D.shape[1], []).append(i)
    worst = 0.0
    for d, group_rows in by.items():
        V = np.stack([out[i] for i in group_rows])
        if d == 1:
            H = V[:, :, 0, 0]
            err = peak(abs(H) - 1)
            e = (
                H[:, g, None] * np.where(anti[g, None], H[:, None].conj(), H[:, None])
                - w[g] * H[:, T[g]]
            )
        else:
            err = peak(V.conj().swapaxes(-1, -2) @ V - np.eye(d))
            e = (
                V[:, g, None]
                @ np.where(anti[g, None, None, None], V[:, None].conj(), V[:, None])
                - w[g, :, None, None] * V[:, T[g]]
            )
        worst = max(worst, peak(e), err)
    assert worst < 1e-7, worst
    return out, types, g, float(worst), blocks, restrictions


def _checked(h, tb, w):
    # Different generic convolutions can separate nearly coincident eigenspaces.
    # Never change the physical group, the factor system or the k point on retry.
    for seed in range(5):
        try:
            result = _decompose(h, tb, w, seed)
            if not np.isfinite(result[3]):
                raise ArithmeticError("Non-finite residual")
            return result
        except (AssertionError, np.linalg.LinAlgError, ArithmeticError) as exc:
            failure = exc
    raise ArithmeticError(
        f"Cannot certify projective decomposition at order {len(w)}, |H|={h}"
    ) from failure


@lru_cache(96)
def _rational(h, tb, phase):
    n = math.isqrt(len(phase))
    w = np.exp((-2j * np.pi / 24) * np.frombuffer(phase, "u1").reshape(n, n))
    return _checked(h, tb, w)


def solve(T, h, w):
    """Return irreducible semilinear matrices and their unitary restrictions."""
    tb = T.astype("<i4", copy=False).tobytes()
    if len(T) <= 128:
        b = np.rint(np.angle(w) * (-12 / np.pi)) % 24
        if peak(w - np.exp((-2j * np.pi / 24) * b)) < 1e-11:
            return _rational(int(h), tb, b.astype("u1").tobytes())
    return _checked(int(h), tb, w)
