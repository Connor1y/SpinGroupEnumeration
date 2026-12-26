"""Release-specific identifiers, aliases and directed cross-family maps."""

from __future__ import annotations

from copy import deepcopy
from collections import defaultdict
from numbers import Integral

from .catalogue import _read, _archive, CatalogueError


def _index(member):
    if member + ".json" not in _archive("links").NameToInfo:
        return {}
    return _read("links", member)


def resolve(family, name, namespace, g, k):
    """Follow the site's provenance rules, explicitly rejecting ambiguous IDs."""
    if namespace not in (
        None,
        "record",
        "catalog",
        "primary",
        "rank-one",
        "identify-0.17.1",
        "legacy-20260604",
    ):
        raise ValueError("Unknown identifier namespace")
    if namespace in ("identify-0.17.1", "legacy-20260604") and family != "SSG":
        raise ValueError("Historical space-group IDs apply only to SSG")
    if namespace == "legacy-20260604" and k > 8:
        raise KeyError(name)
    if namespace == "rank-one" and family not in ("SRG", "SFG", "SCG"):
        raise ValueError("Wrong family for a one-period alias")
    if namespace == "record":
        if family == "SSG" and not name.startswith("B"):
            raise KeyError(name)
        if family != "SSG" and not name[0].isdigit():
            raise KeyError(name)
        return name
    if name.startswith("B"):
        if family == "SSG" and namespace is None:
            return name
        raise KeyError(name)
    if namespace == "primary":
        if not name[0].isdigit():
            raise KeyError(name)
        return name

    def lookup(key):
        return _index(f"aliases/{family}/{key}/{g}").get(name)

    if namespace in ("rank-one", "identify-0.17.1"):
        target = lookup(namespace)
        if target is None:
            raise KeyError(name)
        return target
    chosen = (
        lookup("catalog" if family in ("SSG", "SLG", "SPLG") else "rank-one") or name
    )
    if namespace is None and family == "SSG":
        old = lookup("identify-0.17.1")
        if chosen != name or old not in (None, chosen):
            raise ValueError(
                f"Ambiguous {name}. Set namespace='primary', 'catalog' or 'identify-0.17.1'."
            )
    return chosen


def correspondence(map_id):
    """Retrieve one directed witness. source_to_target uses pre-expansion indices."""
    if (
        isinstance(map_id, bool)
        or not isinstance(map_id, Integral)
        or not 1 <= map_id <= _read("links", "counts")["paths"]
    ):
        raise KeyError(map_id)
    part, i = divmod(int(map_id) - 1, 256)
    row = deepcopy(_read("links", f"maps/{part}")[i])
    f, g = row["pair"].split(":")
    return dict(
        map_id=int(map_id),
        source_family=f,
        source=row["a"],
        target_family=g,
        target=row["b"],
        kind=row["kind"],
        magnetic_basis_map=row["B"],
        origin_numerator=row["o"],
        origin_denominator=row["den"],
        spin_basis_map=row["Q"],
        source_to_target=row["pi"],
        residual=row["error"],
        operation_index_base=0,
    )


def neighbors(group):
    """List links for either endpoint, keeping each witness in its original direction."""
    if not group.release:
        raise CatalogueError("No cross-family map has been registered for this index")
    f = group.family
    ids = _index(f"nodes/{f}/{group.parent}").get(group.identifier, ())
    result = defaultdict(list)
    for i in ids:
        part, pos = divmod(i - 1, 256)
        row = _read("links", f"maps/{part}")[pos]
        a, b = row["pair"].split(":")
        forward = (f, group.identifier) == (a, row["a"])
        if not forward and (f, group.identifier) != (b, row["b"]):
            raise CatalogueError("Incorrect cross-family endpoint")
        destination = (b, row["b"]) if forward else (a, row["a"])
        result[destination].append(dict(id=i, kind=row["kind"], forward=forward))
    return [
        dict(family=f, identifier=a, paths=paths) for (f, a), paths in result.items()
    ]
