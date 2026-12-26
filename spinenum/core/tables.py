"""Obtain and certify one regular-action table per distinct multiplication law."""

import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .characters import certify, digest, gp

CACHE = Path(__file__).resolve().parents[2] / "data/characters/proposals.tsv.gz"


class Tables:
    """The cache locates a proposal. Only the class-algebra verifier accepts it."""

    def __init__(self, fresh=False):
        self.fresh = fresh
        self.used = {}
        self.stats = Counter()
        self.input = {}
        if not fresh:
            with gzip.open(CACHE, "rb") as f:
                for line in f:
                    h, raw = line.rstrip(b"\n").split(b"\t", 1)
                    tag = h.decode("ascii")
                    if tag in self.input:
                        raise ValueError("Duplicate table key")
                    self.input[tag] = raw

    def get(self, T, *, axial=False):
        assert T.ndim == 2 and T.shape[0] == T.shape[1] and 0 < len(T) <= 576
        assert T.dtype.kind in "iu" and T.min() >= 0 and T.max() < len(T)
        tag = digest(T)
        raw = T.astype("<u2").tobytes()
        if tag in self.used:
            saved, e, C, encounter, elementwise = self.used[tag]
            assert raw == saved
            return e, C, elementwise if axial else encounter
        if self.fresh:
            proposal = gp(T)
            self.input[tag] = json.dumps(proposal, separators=(",", ":")).encode(
                "ascii"
            )
        else:
            if tag not in self.input:
                raise KeyError("Unknown law. Regenerate the full input with --gp.")
            proposal = json.loads(self.input[tag])
        e, C, encounter, elementwise, k = certify(T, proposal)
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
