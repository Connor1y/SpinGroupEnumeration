"""Electronic projective irreps and Wigner corepresentations of a little group."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from .core.regular import peak, solve
from .operations import integral
from .standards.catalogue import reference
from .standards.gamma import conventional

DEFAULT = (0.1732050807569, 0.22360679775, 0.2645751311065)


@dataclass(eq=False)
class Representation:
    """One local row. For antiunitary j the operator is D[j] K."""

    id: int
    type: str
    D: np.ndarray = field(repr=False)
    characters: np.ndarray = field(repr=False)
    parts: tuple[int, ...] = ()
    multiplicity: int = 1
    names: dict | None = None

    @property
    def dimension(self):
        return self.D.shape[-1]


@dataclass(eq=False, repr=False)
class LittleGroup:
    """A table in unitary-first order. Ids are local and one-based.

    Columns of characters refer to the first h operations of this table.
    operation_indices indexes the parent SpinGroup.operations, from zero.
    """

    label: str
    spin: str
    k_magnetic: np.ndarray
    operation_indices: np.ndarray
    R: np.ndarray
    t: np.ndarray
    U: np.ndarray
    anti: np.ndarray
    spinor: np.ndarray
    product: np.ndarray
    carry: np.ndarray
    omega: np.ndarray
    generators: np.ndarray
    h: int
    representations: tuple[Representation, ...]
    unitary: tuple[Representation, ...]
    error: float
    little_symbol: str | None
    polarization: dict | None
    k_axis_cell: np.ndarray | None
    k_reciprocal: np.ndarray | None
    affine24: np.ndarray | None
    k0: np.ndarray

    def __repr__(self):
        return f"LittleGroup({self.label!r}, {self.spin!r}, {len(self.anti)} operations, {len(self.representations)} rows)"

    @property
    def double(self):
        return self.spin == "double"

    @property
    def dimensions(self):
        return tuple(v.dimension for v in self.representations)

    @property
    def types(self):
        return tuple(v.type for v in self.representations)

    @property
    def characters(self):
        return np.stack([r.characters for r in self.representations])

    @property
    def unitary_characters(self):
        return np.stack([r.characters for r in self.unitary])

    def character_expression(self, row, operation, *, unitary=False):
        """Recover a sum of roots of unity and its analytic Bloch factor.

        row is the one-based local row ID. operation indexes this table from
        zero. The lift of a finite-order Seitz element fixes the allowed roots,
        including the double-valued sign. Values are verified against D.
        """
        import sympy as sp

        items = self.unitary if unitary else self.representations
        if self.affine24 is None:
            raise ValueError(
                "Select a labelled k position to use exact affine parameters"
            )
        if not 1 <= row <= len(items):
            raise IndexError("Unknown representation row")
        if not 0 <= operation < self.h:
            raise ValueError("Characters are defined only on the unitary subgroup")
        A = items[row - 1].D[operation]
        # D(g)^m = sign * exp(-2 pi i k.L), with L the unreduced Seitz carry.
        power = 0
        L = np.zeros(len(self.k_magnetic), int)
        scalar = 1.0 + 0j
        for m in range(1, self.h + 1):
            L += self.carry[power, operation]
            scalar *= self.omega[power, operation]
            power = int(self.product[power, operation])
            if power == 0:
                break
        if power != 0:
            raise ArithmeticError("Quotient order could not be determined")
        sign = scalar * np.exp(2j * np.pi * (self.k_magnetic @ L))
        half = int(sign.real < 0)
        if abs(sign - (-1) ** half) > 1e-7:
            raise ArithmeticError("Invalid lift sign")
        values = np.linalg.eigvals(A)
        offset = half / 2 - self.k_magnetic @ L
        indices = np.rint(m * np.angle(values) / (2 * np.pi) - offset).astype(int) % m
        predicted = np.exp((2j * np.pi / m) * (indices + offset))
        if peak(predicted - values) > 1e-7 or abs(predicted.sum() - np.trace(A)) > 1e-7:
            raise ArithmeticError("Ambiguous cyclic spectrum")
        a, b, c, d = map(int, L @ self.affine24)
        u, v, w = sp.symbols("u v w", real=True)
        phase = sp.exp(-2 * sp.pi * sp.I * (b * u + c * v + d * w) / (24 * m))
        terms = sum(
            sp.exp(2 * sp.pi * sp.I * sp.Rational(12 * half - a + 24 * int(i), 24 * m))
            for i in indices
        )
        return sp.simplify(sp.expand_complex(terms)) * phase

    @cached_property
    def classes(self):
        """Unitary quotient conjugacy classes, with a flag for phase-varying traces."""
        table = self.product[: self.h, : self.h]
        inverse = table.argmin(axis=1)
        covered = set()
        out = []
        ch = self.characters
        for j in range(self.h):
            if j in covered:
                continue
            members = np.unique(table[table[:, j], inverse])
            covered.update(members.tolist())
            out.append(
                dict(
                    id=len(out) + 1,
                    leader=j,
                    members=members,
                    varying=bool(peak(ch[:, members] - ch[:, j, None]) > 1e-7),
                )
            )
        if len(covered) != self.h:
            raise ArithmeticError("Unitary class partition failed")
        return tuple(out)

    def check(self, *, all_pairs=True):
        """Independently test the physical semilinear product and character norms."""
        j = np.arange(len(self.anti)) if all_pairs else self.generators
        worst = 0.0
        for row in self.representations:
            A = row.D
            worst = max(
                worst, peak(A.conj().swapaxes(-2, -1) @ A - np.eye(row.dimension))
            )
            step = max(1, 260000 // (len(A) * row.dimension**2))
            for start in range(0, len(j), step):
                i = j[start : start + step]
                lhs = A[i, None] @ np.where(self.anti[i, None, None, None], A.conj(), A)
                rhs = self.omega[i, :, None, None] * A[self.product[i]]
                worst = max(worst, peak(lhs - rhs))
        ch = self.characters
        target = [{"U": 1, "a": 1, "b": 4, "c": 2}[t] for t in self.types]
        worst = max(worst, peak(ch.conj() @ ch.T / self.h - np.diag(target)))
        x = self.unitary_characters
        worst = max(worst, peak(x.conj() @ x.T / self.h - np.eye(len(x))))
        if not np.isfinite(worst) or worst > 1e-6:
            raise ArithmeticError(f"Representation residual {worst}")
        return float(worst)


def _position(group, kpoint, uvw):
    ops = group.operations
    D = ops.R.shape[1]
    axes = list(ops.periodic_axes)
    if isinstance(kpoint, str):
        lab = {"Gamma": "Γ", "GM": "Γ"}.get(kpoint, kpoint)
        if len(axes) == 1:
            lab = {"G": "Γ", "u": "Λ", "Lambda": "Λ", "GP": "Λ"}.get(lab, lab)
        if lab not in group.k_labels:
            raise ValueError(
                f"Unknown k point {kpoint!r}. Choose from {group.k_labels}"
            )
        j = group.k_labels.index(lab)
        q = group._positions[1][j]
        u = np.atleast_1d(np.asarray(uvw if uvw is not None else DEFAULT, float))
        if len(axes) == 1 and u.shape == (1,):
            u = np.r_[u, 0.0, 0.0]
        if u.shape != (3,) or not np.isfinite(u).all() or peak(u) > 1000:
            raise ValueError("Expected three finite reduced parameters")
        k = q @ np.r_[1.0, u] / 24
        if (
            len(axes) == 1
            and lab == "Λ"
            and abs(2 * k[axes[0]] - round(2 * k[axes[0]])) < 2e-8
        ):
            raise ValueError("Use Γ or Z at this k")
    else:
        if uvw is not None:
            raise ValueError("An explicit k vector does not take parameters")
        k = np.atleast_1d(np.asarray(kpoint, float))
        if k.shape == (len(axes),) and len(axes) < D:
            full = np.zeros(D)
            full[axes] = k
            k = full
        if k.shape != (D,) or not np.isfinite(k).all() or peak(k) > 1000:
            raise ValueError(
                f"Expected {D} coordinates or {len(axes)} periodic components"
            )
        if np.any(k[[i for i in range(D) if i not in axes]] != 0):
            raise ValueError("Only the periodic directions have reciprocal coordinates")
        lab, j, q = "custom", None, None
    act = ops.R.transpose(0, 2, 1) * (1 - 2 * ops.anti)[:, None, None]
    diff = act @ k - k
    active = (abs(diff[:, axes] - np.rint(diff[:, axes])) < 1e-8).all(axis=1)
    if q is not None:
        exact = (act @ q - q)[:, axes, :]
        exact[:, :, 0] %= 24
        expected = ~exact.any((1, 2))
        if not np.array_equal(active, expected):
            raise ValueError(
                "Parameters change the little group. Use a special k position."
            )
    ix = np.r_[np.flatnonzero(active & ~ops.anti), np.flatnonzero(active & ops.anti)]
    return lab, j, q, k, ix


def _little(ops, ix, double, k0, k):
    pos = np.full(len(ops), -1, dtype=int)
    pos[ix] = np.arange(len(ix))
    table = pos[ops.products(ix[:, None], ix)]
    anti = ops.anti[ix]
    R, t, U, S = ops.R[ix], ops.t[ix], ops.U[ix], ops.spinor[ix]
    h = int((~anti).sum())
    if table.min() < 0 or h < 1 or len(ix) not in (h, 2 * h) or ix[0] != 0:
        raise ArithmeticError("Invalid little-group closure")
    if not np.array_equal(anti[:, None] ^ anti, anti[table]):
        raise ArithmeticError("Antiunitary grading mismatch")
    carry = integral(t[:, None] + (R @ t.T).transpose(0, 2, 1) - t[table])
    nonperiodic = [i for i in range(R.shape[1]) if i not in ops.periodic_axes]
    if nonperiodic and carry[:, :, nonperiodic].any():
        raise ArithmeticError("Nonperiodic translation carry")
    w = np.exp(-2j * np.pi * (carry @ k0))
    if double:
        p = S[:, None] @ np.where(anti[:, None, None, None], S.conj(), S)
        sign = np.sign((p * S[table].conj()).sum((-1, -2)).real)
        if peak(p - sign[:, :, None, None] * S[table]) > 1e-7:
            raise ArithmeticError("Spin lifts are not consistent")
        w *= sign
    phase = np.exp(-2j * np.pi * (t @ (k - k0)))
    omega = w * np.exp(-2j * np.pi * (carry @ (k - k0)))
    actual = (
        w * phase[:, None] * np.where(anti[:, None], phase.conj(), phase) / phase[table]
    )
    if peak(actual - omega) > 1e-7:
        raise ArithmeticError("Parametric Bloch phase mismatch")
    return R, t, U, S, anti, table, carry, h, w, omega, phase


def _order(C):
    # The local numbering is independent of eigenvector phases and of the
    # random right convolution. Keep it fixed along a k stratum.
    trace = C.trace(axis1=1, axis2=2)
    return (
        len(C[0]),
        tuple(
            -np.rint(np.column_stack((trace.real, trace.imag)).ravel() * 1e7).astype(
                int
            )
        ),
    )


def _tables(group, lab, ix, h, w, table, phase, spin):
    mats, kinds, gs, error, blocks, parts = solve(table, h, w)
    kept = list(range(len(mats)))
    expected = h
    if group.spin_dimension == 1 and spin == "single":
        z_index = np.flatnonzero(ix == 2 * group.operations.section_size)
        if len(z_index) != 1:
            raise ArithmeticError("Missing collinear pi rotation")
        z = int(z_index[0])
        kept = []
        for i, C in enumerate(mats):
            if peak(C[z] - np.eye(len(C[0]))) < 1e-7:
                kept.append(i)
            elif peak(C[z] + np.eye(len(C[0]))) > 1e-7:
                raise ArithmeticError("Ambiguous collinear sector")
        expected = h // 2
    basis = sorted({a for i in kept for a in parts[i]}, key=lambda j: _order(blocks[j]))
    if sum(blocks[i].shape[-1] ** 2 for i in basis) != expected:
        raise ArithmeticError("Incomplete unitary decomposition")
    number = {j: i + 1 for i, j in enumerate(basis)}
    unitary = []
    for j in basis:
        D = blocks[j] * phase[:h, None, None]
        unitary.append(Representation(number[j], "U", D, D.trace(axis1=1, axis2=2)))
    if lab == "Γ" and spin == "single":
        names = conventional(
            group, group.operations.R[ix[:h]], [r.characters for r in unitary]
        )
        for r, n in zip(unitary, names, strict=True):
            r.names = n
    rows = []
    for i in sorted(
        kept, key=lambda j: (mats[j].shape[-1], sorted(number[k] for k in parts[j]))
    ):
        D = mats[i] * phase[:, None, None]
        sub = tuple(sorted(number[j] for j in parts[i]))
        mult = 2 if kinds[i] == "b" else 1
        chi = D[:h].trace(axis1=1, axis2=2)
        if peak(chi - mult * sum(unitary[j - 1].characters for j in sub)) > 1e-7:
            raise ArithmeticError("Invalid restriction to the unitary subgroup")
        rows.append(
            Representation(
                len(rows) + 1,
                kinds[i],
                D,
                chi,
                sub,
                mult,
                unitary[sub[0] - 1].names if len(sub) == mult == 1 else None,
            )
        )
    return tuple(rows), tuple(unitary), gs.copy(), error


def calculate(group, kpoint, spin, uvw, verify):
    if spin not in ("single", "double"):
        raise ValueError("spin must be 'single' or 'double'")
    if verify not in ("generators", "all"):
        raise ValueError("verify must be 'generators' or 'all'")
    lab, j, q, k, ix = _position(group, kpoint, uvw)
    k0 = q[:, 0] / 24 if q is not None else k.copy()
    R, t, U, S, anti, table, carry, h, w, omega, phase = _little(
        group.operations, ix, spin == "double", k0, k
    )
    reps, unitary, gs, error = _tables(group, lab, ix, h, w, table, phase, spin)
    symbol = pol = k_axis = k_rec = None
    e = group._entry
    if e and j is not None:
        symbol = e["little"][j]
        if group.family == "SSG":
            pol = reference("polarization")[str(e["pg"][j])]
        else:
            pol = e["pol"][j]
    if e and group.family == "SSG":
        k_axis = np.asarray(group.frames["axis_to_mag"]).T @ k
    elif e and group.family in ("SLG", "SPLG"):
        k_rec = np.asarray(e["frames"]["primitive_to_reciprocal"]) @ k
    result = LittleGroup(
        lab,
        spin,
        k,
        ix,
        R,
        t,
        U,
        anti,
        S,
        table,
        carry,
        omega,
        gs,
        h,
        reps,
        unitary,
        error,
        symbol,
        deepcopy(pol),
        k_axis,
        k_rec,
        q.copy() if q is not None else None,
        k0,
    )
    result.error = max(error, result.check(all_pairs=verify == "all"))
    return result
