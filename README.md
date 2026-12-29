# SpinGroupEnumeration

Install one Python package to regenerate commensurate spin groups, Wyckoff orbits, Brillouin zones and electronic representations offline. The package carries ordinary parent data and compact conventions for the six catalogues. Electronic matrices are computed on demand.

[中文上手](docs/zh.md) · [121 条约定](docs/conventions.zh.md) · [Enumeration](docs/method.md) · [Extension to larger indices](docs/extension.md) · [Validation](docs/validation.md) · [Census file formats](docs/formats.md)

## Install

Use a Python 3.12 environment for the tested configuration. Repository read access is required for the private release. Install the [wheel from the release page](https://github.com/Connor1y/SpinGroupEnumeration/releases/tag/v0.2.0rc1) or use authenticated Git.

~~~sh
python -m pip install "git+https://github.com/Connor1y/SpinGroupEnumeration.git@v0.2.0rc1"
~~~

From a source checkout use `python -m pip install .`. The package depends on NumPy, SciPy, SymPy and mpmath. A standard wheel installation needs no FindSpinGroup server, Julia, PARI/GP or locally compiled verifier. Keep Python assertions enabled.

## Enumerate and query

~~~python
from spinenum import enumerate_groups, get_group

# Stream the 216 Pbcn groups of exactly this translation index.
for g in enumerate_groups("SSG", parent=60, ik=8, wp=True, bz=True):
    print(g.identifier, g.operations.R.shape, g.wp["Multiplicity"])

# Generate only the requested k positions and electronic sectors.
g = get_group("SSG", "60.1.8.73", wp=True, bz=True,
              rep="both", kpoints=["Γ", "Z"])
r = g.rep["Γ"]["single"]
print(g.symbol, g.generator_indices)
print(len(g.operations), len(g.k_labels), len(g.bz["path"]))  # 64 27 26
print(r.dimensions, r.types, r.characters.shape)
print(r.representations[0].D)     # operation × row × column
print(r.character_expression(5, 1))  # sqrt(2), local 1-based row, 0-based operation
~~~

- Omit `parent` to stream every parent of a family. Use `ik=13` for exactly 13, `ik=[13, 16]` for a selection, or `max_ik=16` for every index from 1 to 16. A valid profile can have zero members.
- Group operations are always generated. `wp=True` adds representative coordinates, stabilizers, orbit positions, moment projectors and transported moments. `bz=True` adds available metric, reciprocal coordinates and paths. `rep=True` and `rep="both"` request both sectors. Use `"single"` or `"double"` to limit the calculation.
- Omitting `kpoints` with `rep` computes every named position. For larger jobs, call `g.iter_representations()` to stream one table at a time. `g.representation("A", "double", uvw=(.19,0,0))` evaluates a parameterized stratum. `g.representation([.19,0,.5])` accepts an explicit magnetic reciprocal vector.
- Use `g.correspondences()` to find other family records, then `spinenum.correspondence(map_id)` for the actual coordinate maps and operation permutation. Transfer of electronic row numbers is outside that correspondence.

## Extend and store

~~~python
from spinenum import build_database, Database, enumerate_groups

# Above the registered range the programme solves exact spin-plane relations.
g = next(enumerate_groups("SSG", parent=60, ik=13, wp=True, bz=True))
print(g.local_id, g.identifier, g.bz["matched"])  # ext1/SSG/60/13/1 None True

# Run again with the same options to resume. Add more options to enrich the file.
build_database("rod.sqlite", "SRG", parent=2, max_ik=16,
               wp=True, bz=True, rep="both", kpoints=["Γ", "Z"])
with Database("rod.sqlite") as db:
    item = next(db.search("SRG", parent=2, ik=13))
    saved = db.representation("SRG", item["local_id"], "Z", "double")
    print(saved.dimensions)
~~~

A CLI is available for the same batch operation.

~~~sh
spinenum build rod.sqlite --family SRG --parent 2 --max-ik 16 --wp --bz --rep both --kpoints Gamma Z
~~~

The SQLite store commits completed work and keeps different families, indices and sectors separate. Read one stored group with `db.get_group(family, key, rep=True)`. The store uses the standard parameter values. Custom values are evaluated directly with `g.representation`. A full matrix table grows at least quadratically with the order of its unitary part. Start with selected k labels and avoid collecting a complete family into a Python list.

## Numbered release and conventions

The six-family reference `six-20261225.2` uses $1\le i_k\le12$. Its 4,932 parent/index profiles are checked against exact ordered-orbit fingerprints before names are attached. Operations, symbol slots, k labels and paths use the release frames. Electronic rows have **local** IDs and matrix bases. Compare Wigner type, dimension and unitary characters after aligning operation order, spin lifts and the Bloch section. An antiunitary operation acts as `D[j] K`.

| Family | Real space and periodic rank (D, p) | Parents | Before affine reduction | Collinear | Coplanar | Noncoplanar | Orbits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SSG · space | (3, 3) | 230 | 527,425 | 1,421 | 29,545 | 185,750 | 216,716 |
| SLG · layer | (3, 2) | 80 | 89,894 | 448 | 6,922 | 39,827 | 47,197 |
| SPLG · plane | (2, 2) | 17 | 8,387 | 63 | 729 | 2,737 | 3,529 |
| SRG · rod | (3, 1) | 75 | 40,540 | 319 | 6,490 | 24,069 | 30,878 |
| SFG · frieze | (2, 1) | 7 | 1,393 | 24 | 308 | 913 | 1,245 |
| SCG · chain | (1, 1) | 2 | 186 | 5 | 54 | 105 | 164 |

The 299,729 records carry family labels. Some lower-dimensional groups embed into higher-dimensional families. Keep the family with the parent number. All six families use three physical spin components. The three columns by configuration refer to the dimension of the span of the ordered moments.

The family and identifier must be supplied together. At seven historical SSG conflicts, specify `namespace="catalog"`, `"primary"` or `"identify-0.17.1"`. `namespace="record"` accepts the frozen record key. Full identifiers retain `.L`, `.P` or a numbered planar suffix.

The extension accepts larger positive indices subject to computation and memory. It uses parent-aligned magnetic HNF axes, local IDs and certified k-template matches. It leaves unpublished international names, site-symmetry strings, cross-family maps, registered generator slots and material identification numbers unset. Lower-dimensional catalogues supply parameterized k lines. Only the bulk catalogue specifies an ordered segment list.

## Reproduce the audit

~~~sh
python -m unittest discover -s tests -v
python -m spinenum --family SSG --parent 60 --ik 8 --check --matrices --representatives
python -m spinenum --check --check-parents --matrices --representatives
python -m tools.check_catalogue
python -m tools.check_extension --ik 9 10 11 12
python -m tools.check_extension --ik 13 14 15 16
~~~

The standalone census CLI without `build` audits the numbered range. Each run writes a new output directory. `--gp` independently regenerates the ordinary character proposals if PARI/GP is installed. [Input provenance, test scope and rebuilding the compact files](docs/validation.md) explain which checks need the original scientific snapshot. Notices for the source data and adapted code are in [licenses](licenses).
