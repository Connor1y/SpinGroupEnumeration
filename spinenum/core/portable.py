"""Portable class-algebra and product verification, with no runtime compiler."""

from functools import lru_cache
import numpy as np


def product_error(d, n, table, matrices):
    """Bound peak memory even when the finite section has many operations."""
    assert matrices.shape == (n, d, d) and table.shape == (n, n)
    worst = 0.0
    for start in range(0, n, 64):
        error = (
            matrices[start : start + 64, None] @ matrices[None]
            - matrices[table[start : start + 64]]
        )
        if not np.isfinite(error).all():
            return float("inf")
        worst = max(worst, float(np.abs(error).max()))
    return worst


def class_tensor(T, C, k):
    """Validate class fibres and return class sum counts, representatives, inverse, square."""
    n = len(T)
    ix = np.arange(n)
    assert np.array_equal(T[:, 0], ix) and np.array_equal(T[0], ix)
    assert (C >= 0).all() and (C < k).all() and C[0] == 0
    sizes = np.bincount(C, minlength=k)
    assert sizes[0] == 1 and sizes.min() > 0
    inverse = T.argmin(axis=1)
    assert not T[inverse, ix].any() and not T[ix, inverse].any()
    reps = np.unique(C, return_index=True)[1]
    conjugates = T[T[:, reps], inverse[:, None]]
    assert np.array_equal(
        C[conjugates], np.broadcast_to(np.arange(k), conjugates.shape)
    )
    assert np.array_equal(
        1 + np.count_nonzero(np.diff(np.sort(conjugates, axis=0), axis=0), axis=0),
        sizes,
    )
    rev = C[inverse[reps]]
    sq = C[T[reps, reps]]
    assert np.array_equal(rev[C], C[inverse]) and np.array_equal(sq[C], C[T.diagonal()])
    if k > 512 or k**3 > 32_000_000:
        raise ValueError(
            f"Quotient has {k} classes. A sparse class certificate is required at this size."
        )
    tags = (C[:, None] * k + C) * k + C[T]
    counts = np.bincount(tags.ravel(), minlength=k**3).reshape(k, k, k)
    assert np.array_equal(counts, counts.swapaxes(0, 1))
    assert (counts % sizes == 0).all() and np.array_equal(
        counts.sum(axis=-1), np.outer(sizes, sizes)
    )
    return sizes, counts, reps, rev, sq


@lru_cache(256)
def reduce_powers(poly):
    """Rows are 1, x, ..., x^(2d-2) reduced modulo the supplied monic polynomial."""
    d = len(poly) - 1
    assert poly[-1] == 1
    result = [[int(a == b) for b in range(d)] for a in range(d)]
    for _ in range(d - 1):
        prev = result[-1]
        result.append(
            [x - prev[-1] * y for x, y in zip([0] + prev[:-1], poly[:-1], strict=True)]
        )
    peak = max(abs(x) for v in result for x in v)
    return np.array(result, dtype=np.int64 if peak < 2**62 else object), peak


def certify_center(n, k, d, T, C, X, S, poly):
    """Check all homomorphism products, character norms and FS indicators in Z[x]/Phi."""
    assert X.shape == (k, k, d) and C.shape == (n,) and S.shape == (k,)
    sizes, counts, reps, rev, sq = class_tensor(T, C, k)
    degree = X[:, 0, 0]
    assert (degree > 0).all() and sum(int(x) ** 2 for x in degree) == n
    assert not X[:, 0, 1:].any() and np.abs(S).max() <= 1
    red, peak = reduce_powers(tuple(map(int, poly)))
    # Product reduction sums at most d^2 terms. The size factors
    # and the total multiplicity for one class pair are both <= n^2.
    maxval = max(int(X.max()), -int(X.min()))
    bound = n * n * maxval * maxval * (d * d * peak + 1)
    if bound >= 2**62:
        X = X.astype(object)
        red = red.astype(object)
    flat = X.reshape(-1, d)
    if flat.dtype == object:
        choices, ids = np.unique(flat.astype(np.int64), axis=0, return_inverse=True)
        choices = choices.astype(object)
    else:
        choices, ids = np.unique(flat, axis=0, return_inverse=True)
    ids = ids.reshape(k, k)
    assert len(set(map(tuple, ids))) == k
    # Only multiply distinct coefficient vectors. Accumulate the product
    # by convolution before reducing, without any floating-point cast.
    m = len(choices)
    if m * m * (2 * d - 1) > 32_000_000:
        raise ValueError(
            "The character polynomial tensor is too large for the portable verifier."
        )
    terms = np.zeros((m, m, 2 * d - 1), dtype=choices.dtype)
    for a in range(d):
        terms[:, :, a : a + d] += choices[:, a, None, None] * choices[None]
    pair = terms @ red
    expected = np.zeros((k, d), dtype=X.dtype)
    expected[:, 0] = n
    assert np.array_equal(
        (pair[ids, ids[:, rev]] * sizes[None, :, None]).sum(1), expected
    )
    assert np.array_equal(
        (X[:, sq] * sizes[None, :, None]).sum(1), expected * S[:, None]
    )
    aa, bb = np.triu_indices(k)
    # The sparse right side has few nonzero target classes. Chunk
    # the class pairs to avoid large allocations for a single profile.
    chunk = max(1, 750_000 // (k * d))
    for start in range(0, len(aa), chunk):
        a, b = aa[start : start + chunk], bb[start : start + chunk]
        products = counts[a, b]
        r, j = np.nonzero(products)
        begins = np.flatnonzero(np.r_[True, r[1:] != r[:-1]])
        lhs = pair[ids[:, a], ids[:, b]] * (sizes[a] * sizes[b])[None, :, None]
        rhs = np.add.reduceat(X[:, j] * products[r, j][None, :, None], begins, axis=1)
        if not np.array_equal(lhs, rhs * degree[:, None, None]):
            raise ArithmeticError(
                "Class-sum multiplication failed for a character proposal."
            )
