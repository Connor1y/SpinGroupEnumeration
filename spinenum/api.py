"""Streaming public API for the six commensurate spin-group families."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from functools import cached_property
from numbers import Integral
import re

import numpy as np

from .core.realize import Realizer
from .core.tables import Tables
from .operations import Operations, spatial_section, transport
from .standards.catalogue import (
    MAX_IK,
    RELEASE,
    CatalogueError,
    coordinates,
    frames,
    records,
    zone_data,
)
from .sweep import FAMILIES, census_rows


@dataclass(eq=False)
class SpinGroup:
    """A generated orbit representative with optional derived data.

    H embeds the translation lattice Tm in the parent primitive basis.
    setting and origin send H coordinates to the operation frame.
    """

    family: str
    parent: int
    ik: int
    it: int
    spin_dimension: int
    ordinal: int
    identifier: str | None
    record_id: str | None
    orbit_size: int
    kernel: np.ndarray = field(repr=False)
    H: np.ndarray = field(repr=False)
    setting: np.ndarray = field(repr=False)
    origin: np.ndarray = field(repr=False)
    spin_basis: np.ndarray = field(repr=False)
    operations: Operations = field(repr=False)
    _entry: dict | None = field(repr=False)
    extension: tuple | None = field(default=None, repr=False)
    wp: dict | None = field(default=None, repr=False)
    bz: dict | None = field(default=None, repr=False)
    rep: dict | None = field(default=None, repr=False)

    @property
    def local_id(self):
        """Versioned local index for generated data, distinct from a public catalogue ID."""
        if self.identifier is not None:
            return f"{RELEASE}/{self.family}/{self.identifier}"
        return f"ext1/{self.family}/{self.parent}/{self.ik}/{self.ordinal}"

    @property
    def dimensions(self):
        return FAMILIES[self.family][:2]

    @property
    def release(self):
        return RELEASE if self._entry else None

    @property
    def symbol(self):
        return self._entry["symbol"] if self._entry else None

    @property
    def generator_indices(self):
        """Indices of the international symbol slots, in the section's order."""
        return tuple(self._entry["slots"]) if self._entry else None

    @property
    def l(self):  # noqa: E743 - the frozen registry field for L0
        return self._entry["l"] if self._entry else None

    @property
    def acc(self):
        return self._entry["acc"] if self._entry else None

    @property
    def group_type(self):
        return self._entry["typ"] if self._entry else ("k" if self.it == 1 else "g")

    @property
    def international(self):
        if not self._entry:
            return None
        return dict(
            symbol=self.symbol,
            raw=self._entry["raw"],
            type=self.group_type,
            basis=self._entry["basis"],
            generator_indices=self.generator_indices,
            generator_lifts=self.generators,
            chart=deepcopy(self._entry["chart"]),
        )

    @cached_property
    def generators(self):
        """International generator slots with conventional and primitive copies."""
        if not self._entry:
            return None
        from .standards.lifts import slots

        e, ops = self._entry, self.operations
        ix = e["slots"]
        chart = e["chart"]
        annotations = e["annotations"]
        if len(ix) != len(annotations):
            raise CatalogueError("Missing generator annotation")
        D, p = self.dimensions
        if p > 1:
            return tuple(slots(ops.R, ops.t, chart, ix, annotations, p))
        return tuple(
            dict(
                slot_zero_based=j,
                primitive_operation_index=i,
                primitive_translation=ops.t[i].tolist(),
                symbol_section_translation=v.copy(),
                annotation=v.copy(),
                conventional_copy_zero_based=0,
                conventional_translation=(
                    np.asarray(v) / chart["conventional_steps"]
                ).tolist(),
                magnetic_shift=[0] * D,
                symbol_lift_for_conventional_copy=v.copy(),
                annotation_matches_magnetic_lift=True,
            )
            for j, (i, v) in enumerate(zip(ix, annotations, strict=True))
        )

    @cached_property
    def frames(self):
        if not self._entry:
            return None
        return {
            **frames(self.family, self._entry, self.dimensions[0]),
            **deepcopy(self._entry["chart"]),
        }

    @cached_property
    def _positions(self):
        if self._entry:
            return coordinates(self.family, self._entry, self.operations.R.shape[1])
        z = self.brillouin_zone()
        return z["names"], np.array(z["affine24"])

    @property
    def k_labels(self):
        return tuple(s.split(":")[0] for s in self._positions[0])

    def correspondences(self):
        """Return all directed paths to related entries in the other five families."""
        from .standards.links import neighbors

        return neighbors(self)

    def wyckoff(self):
        """Compute affine Wyckoff orbits, stabilizers and allowed magnetic moments."""
        from .wyckoff import positions

        return positions(self)

    def brillouin_zone(self):
        """Return the metric, named k strata and paths for this setting."""
        if self._entry:
            return zone_data(self.family, self._entry, self.operations)
        from .zone import intrinsic_zone

        return intrinsic_zone(self)

    def representation(self, kpoint, spin="double", *, uvw=None, verify="generators"):
        """Solve at a reference label or at explicit magnetic reciprocal coordinates.

        For an explicit vector use only the periodic components or all operation
        coordinates, with zeros in the nonperiodic directions.
        """
        from .representations import calculate

        return calculate(self, kpoint, spin, uvw, verify)

    def iter_representations(self, kpoints=None, spin="both", *, verify="generators"):
        """Stream one little group at a time, in the catalogue's k-position order."""
        sectors = _sectors(spin)
        selected = _kpoints(kpoints)
        if selected is None:
            selected = tuple((label, None) for label in self.k_labels)
        for k, uvw in selected:
            for sector in sectors:
                yield self.representation(k, sector, uvw=uvw, verify=verify)


def _sectors(value):
    if value is True or value == "both":
        return ("single", "double")
    if value is False:
        return ()
    if value in ("single", "double"):
        return (value,)
    raise ValueError("rep must be False, True, 'single', 'double' or 'both'")


def _kpoints(value):
    if value is None:
        return None
    if isinstance(value, str):
        value = (value,)
    if isinstance(value, Mapping):
        result = tuple(value.items())
    else:
        result = tuple((k, None) for k in value)
    if not result or not all(isinstance(k, str) and k for k, _ in result):
        raise ValueError("Use k labels or a mapping from labels to parameters")
    if len({k for k, _ in result}) != len(result):
        raise ValueError("Repeated k label")
    return result


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _inputs(family, parent, ik, max_ik):
    if not isinstance(family, str) or family.upper() not in FAMILIES:
        raise ValueError("Choose one of " + ", ".join(FAMILIES))
    family = family.upper()
    if parent is not None:
        parent = _positive(parent, "parent")
        if parent > FAMILIES[family][2]:
            raise ValueError(f"Invalid {family} parent {parent}")
    if (ik is None) == (max_ik is None):
        raise ValueError("Specify exactly one of ik and max_ik")
    if max_ik is not None:
        ks = range(1, _positive(max_ik, "max_ik") + 1)
    elif isinstance(ik, Integral):
        ks = (_positive(ik, "ik"),)
    else:
        try:
            ks = tuple(_positive(k, "ik") for k in ik)
        except TypeError as exc:
            raise ValueError("ik must be a positive integer or sequence") from exc
        if not ks or len(set(ks)) != len(ks):
            raise ValueError("ik needs distinct indices")
    return family, parent, ks


def _generate(
    family, parent, indices, *, wp, bz, sectors, selection, filter_id, verify
):
    from .extension import generate

    def stream():
        frozen = tuple(n for n in range(1, MAX_IK + 1) if n in indices)
        if frozen:
            yield from _catalogued(family, parent, frozen, filter_id)
        for n in indices:
            if n > MAX_IK:
                for group in generate(family, parent, n):
                    if filter_id is None or group.local_id == filter_id:
                        yield group

    for group in stream():
        if wp:
            group.wp = group.wyckoff()
        if bz:
            group.bz = group.brillouin_zone()
        if sectors:
            group.rep = {}
            selected = (
                selection
                if selection is not None
                else ((label, None) for label in group.k_labels)
            )
            for k, uvw in selected:
                for sector in sectors:
                    r = group.representation(k, sector, uvw=uvw, verify=verify)
                    if sector in group.rep.setdefault(r.label, {}):
                        raise ValueError("Repeated k label " + r.label)
                    group.rep[r.label][sector] = r
        yield group


def _catalogued(family, parent, indices, filter_id):
    tables = Tables()
    for counts, spatial, blocks in census_rows([family], parent, indices, tables):
        g, n = counts["parent"], counts["ik"]
        entries = records(counts, spatial, blocks)
        pos = 0
        for block in blocks:
            if not block.rows:
                continue
            section = spatial_section(spatial, block)
            realizer = None
            for row in block.rows:
                pos += 1
                e = entries[pos - 1] if entries else None
                ident = e["identifier"] if e else None
                rec = f"B{g:03}-{n:02}-{pos:05}" if e and family == "SSG" else ident
                if filter_id is not None and filter_id not in (
                    ident,
                    rec,
                    (e or {}).get("alias"),
                ):
                    continue
                d, it = row["d"], row["it"]
                if e and (d, it) != (e["d"], e["it"]):
                    raise CatalogueError(f"Spin dimension or index mismatch for {rec}")
                if realizer is None:
                    realizer = Realizer(block.T, block.e, block.classes, block.chars)
                u, ker, *_ = realizer.build(row["parts"], d, it * n)
                if np.flatnonzero(ker).tolist() != row["kernel"]:
                    raise ArithmeticError("Kernel mismatch")
                H, R, t = section
                dimension = H.shape[0]
                # The plane website uses the unrotated normal as a third storage
                # coordinate. Keep it for both the Seitz and reciprocal arrays.
                if family == "SPLG":
                    R3 = np.tile(np.eye(3, dtype=int), (len(R), 1, 1))
                    R3[:, :2, :2] = R
                    R, t = R3, np.pad(t, ((0, 0), (0, 1)))
                    dimension = 3
                A = np.eye(dimension, dtype=int)
                shift = np.zeros(dimension)
                spin = np.eye(3)
                if e and "A" in e:
                    A = np.asarray(e["A"], int)
                    shift = np.asarray(e.get("shift", shift), float)
                    R, t = transport(
                        (H, R, t), A, shift, layer=family in ("SLG", "SPLG")
                    )
                if e and "spin_basis" in e:
                    spin = np.asarray(e["spin_basis"], float)
                ops = Operations.from_action(
                    R, t, u, block.T, spatial["periodic_axes"], spin
                )
                group = SpinGroup(
                    family,
                    g,
                    n,
                    it,
                    d,
                    pos,
                    ident,
                    rec,
                    row["orbit_size"],
                    np.flatnonzero(ker),
                    H.copy(),
                    A,
                    shift,
                    spin,
                    ops,
                    e,
                )
                yield group


def enumerate_groups(
    family,
    *,
    parent=None,
    ik=None,
    max_ik=None,
    wp=False,
    bz=False,
    rep=False,
    kpoints=None,
    verify="generators",
):
    """Enumerate one family. Set ik to one index or an iterable, or max_ik for 1..n.

    Each group always carries its operations. wp and bz opt into those results.
    rep=True requests both electronic sectors. kpoints defaults to all named
    positions, and may be e.g. ['Γ','Z'] or {'Λ':(0.21,0,0)}.
    """
    family, parent, indices = _inputs(family, parent, ik, max_ik)
    sectors = _sectors(rep)
    if not isinstance(wp, bool) or not isinstance(bz, bool):
        raise TypeError("wp and bz must be booleans")
    if kpoints is not None and not sectors:
        raise ValueError("kpoints requires rep")
    if verify not in ("generators", "all"):
        raise ValueError("verify must be 'generators' or 'all'")
    return _generate(
        family,
        parent,
        indices,
        wp=wp,
        bz=bz,
        sectors=sectors,
        selection=_kpoints(kpoints),
        filter_id=None,
        verify=verify,
    )


def get_group(
    family,
    identifier,
    *,
    namespace=None,
    wp=False,
    bz=False,
    rep=False,
    kpoints=None,
    verify="generators",
):
    """Regenerate a named group, always using (family, identifier) as its key."""
    from .standards.links import resolve

    ident = str(identifier).strip()
    if not isinstance(family, str) or family.upper() not in FAMILIES:
        raise ValueError("Unknown group family")
    family = family.upper()
    if ident.startswith(RELEASE + "/" + family + "/"):
        ident = ident.rsplit("/", 1)[1]
        namespace = "primary"
    ext = re.fullmatch(r"ext1/([A-Z]+)/(\d+)/(\d+)/(\d+)", ident)
    if ext:
        if namespace is not None or family != ext[1] or int(ext[3]) <= MAX_IK:
            raise KeyError((family, ident))
    else:
        ident = ident.upper()
    a = re.fullmatch(r"B(\d{3})-(\d{2})-\d{5}", ident)
    b = re.fullmatch(r"[RFC]?(\d+)\.\d+\.(\d+)\.\d+(?:\.[A-Za-z]+\d*)?", ident)
    if not (a or b or ext):
        raise KeyError((family, ident))
    parent, k = map(int, ext.groups()[1:3] if ext else (a or b).groups())
    family, parent, indices = _inputs(family, parent, k, None)
    if not ext and k > MAX_IK:
        raise CatalogueError(f"{RELEASE} only assigns identifiers for ik <= {MAX_IK}")
    if not ext:
        ident = resolve(family, ident, namespace, parent, k)
    sectors = _sectors(rep)
    if kpoints is not None and not sectors:
        raise ValueError("kpoints requires rep")
    if not isinstance(wp, bool) or not isinstance(bz, bool):
        raise TypeError("wp and bz must be booleans")
    if verify not in ("generators", "all"):
        raise ValueError("verify must be 'generators' or 'all'")
    rows = _generate(
        family,
        parent,
        indices,
        wp=wp,
        bz=bz,
        sectors=sectors,
        selection=_kpoints(kpoints),
        filter_id=ident,
        verify=verify,
    )
    try:
        return next(rows)
    except StopIteration:
        raise KeyError((family, ident)) from None
