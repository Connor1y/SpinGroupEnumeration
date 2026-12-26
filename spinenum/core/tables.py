"""Obtain and certify one regular-action table per distinct multiplication law."""

import gzip
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

import numpy as np

from .characters import certify, digest, gp

CACHE = Path(__file__).resolve().parents[1] / "data/characters/proposals.tsv.gz"


@lru_cache(1)
def _proposals():
    data = {}
    with gzip.open(CACHE, "rb") as f:
        for line in f:
            h, raw = line.rstrip(b"\n").split(b"\t", 1)
            tag = h.decode("ascii")
            if tag in data:
                raise ValueError("Duplicate table key")
            data[tag] = raw
    return MappingProxyType(data)


class Tables:
    """The cache locates a proposal. Only the class-algebra verifier accepts it."""

    def __init__(self, fresh=False, *, discover=False):
        self.fresh = fresh
        self.discover = discover
        self.used = {}
        self.stats = Counter()
        self.input = {}
        # Keep one cyclotomic realization throughout each independent replay.
        # For example, a cyclic order-14 group may use conductor 7 in GP,
        # while the class-sum solver uses exponent 14 for the same field.
        if not fresh and not discover:
            self.input = _proposals()

    def get(self, T, *, axial=False):
        assert T.ndim == 2 and T.shape[0] == T.shape[1] and 0 < len(T)
        if len(T) > 65535:
            raise ValueError(
                "The finite quotient is too large for the dense table format"
            )
        assert T.dtype.kind in "iu" and T.min() >= 0 and T.max() < len(T)
        tag = digest(T)
        raw = T.astype("<u2").tobytes()
        if tag in self.used:
            saved, e, C, encounter, elementwise = self.used[tag]
            assert raw == saved
            return e, C, elementwise if axial else encounter
        extended = self.discover
        if self.fresh:
            proposal = gp(T)
            self.input[tag] = json.dumps(proposal, separators=(",", ":")).encode(
                "ascii"
            )
        elif self.discover:
            from .discover import propose

            proposal = propose(T)
        else:
            if tag not in self.input:
                raise KeyError("Unknown law. Regenerate the full input with --gp.")
            proposal = json.loads(self.input[tag])
        e, C, encounter, elementwise, k = certify(T, proposal, extended=extended)
        assert C[0] == 0 and np.all(encounter[:, 0, 1:] == 0)
        self.stats.update(tables=1, characters=k, low_degree_real=len(encounter))
        self.used[tag] = (raw, e, C, encounter, elementwise)
        return e, C, elementwise if axial else encounter

    def save(self, path):
        if not self.fresh:
            raise RuntimeError("Only fresh runs can write proposals")
        with path.open("xb") as f:
            with gzip.GzipFile(
                filename="", fileobj=f, mode="wb", mtime=0, compresslevel=6
            ) as archive:
                for tag, raw in sorted(self.input.items()):
                    archive.write(tag.encode("ascii") + b"\t" + raw + b"\n")
