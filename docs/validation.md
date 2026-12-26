# Provenance and verification

The portable package implements the discrete enumeration underlying the six-family review release `six-20261225.2`. It takes ordinary spatial parents, recomputes the affine action and generates the spin groups. The web reader, material identification project and historical catalogues are separate.

## Inputs

| Resource | Source and use |
| --- | --- |
| [Bulk parents](../data/parents/bulk.json) | The archived census selected the first Hall setting per international space-group number in spglib 2.6.0. The input includes the conventional operations and the integral conventional-to-primitive change. The loader checks the primitive section and centring multiplicities. |
| [Layer parents](../data/parents/film.json) | The 80 ordinary primitive sections used in the layer enumeration, extracted from the historical parent registry. The loader checks the group law, the signed normal and the plane subset. Neither parent file contains spin-group rows or a stored list of normalizer moves. |
| [One-period parents](../data/parents/axial) | Crystalline.jl rotation, translation, generator and group tables, with source object identifiers in [manifest.json](../data/parents/axial/manifest.json). The code parses the data without executing Julia. A second set of general positions comes from PyXtal 1.1.5. The ordinary rod operations must agree for all 75 parents. |
| [Character proposals](../data/characters/proposals.tsv.gz) | The 7,380 distinct regular-action tables regenerated with PARI/GP 2.17.2. Each compressed line contains a lookup key, one tab and a JSON array of cyclotomic order, class labels, indicators and coefficients. The checker validates the arrays against the multiplication law before first use and compares the full law on reuse. |
| [Counts](../reference/counts.csv) and [profile hashes](../reference/profiles.sha256) | Independent regression targets derived from the earlier bulk, film, rod and native lower-dimensional enumerations. Only the optional final comparison reads them. The sources of the count tables are recorded by digest in [inputs.json](../reference/inputs.json). |

The original PyXtal wheel used for the two axial inputs had SHA-256 `da846e8708659b1744c4140569ef76538113cda37d9415a1f211e7df8d1294cb`. The two symbol sources have typographic differences for rods 7 and 75. Their stored spatial operations agree. Relevant third-party notices are in [licenses](../licenses). No third-party source is fetched by the runner.

## What is compared

Each reference digest covers a single JSON object with keys sorted, ASCII escaping, and commas and colons as separators without whitespace. It includes the full spatial section, lattice order, translation representatives, conjugacy classes, exact low-degree character coefficients, ordered representatives, kernels, orbit sizes, point indices and counts. It excludes timestamps and floating-point matrices. The key in the second field is `family/parent/ik`.

A digest mismatch after counts match can be caused by a different section, a changed representation order or another legitimate choice of representative. Inspect the full character and affine transport before using identifiers. Do not replace a reference file to silence that failure.

The original comparison also ran an independent traversal with a different ordering of Hermite forms and irreducible characters. It reproduced all affine orbits and selected a different representative in 25,539 space, 4,057 layer and 547 plane records. Restoring the historical traversal recovered the original ordered records across all six catalogues. No web data or name lookup enters that selection.

## Full-run checks

The tested system used Python 3.12.7, NumPy 2.4.1, SymPy 1.14.0, mpmath 1.3.0, Apple Clang and PARI/GP 2.17.2. The runner builds two small native checkers in a private temporary directory using `CC` and `CXX` or their system defaults. Keep assertions enabled. The pinned checks cover 26,335 bulk and 3,160 layer parent pairs, 158,330 complex characters across the distinct finite laws, and a separate native spectrum match for all 1,409 frieze and chain records.

| Family | Spin action matrices | Ordered products |
| --- | ---: | ---: |
| SSG | 12,755,737 | 1,179,708,291 |
| SLG | 1,913,936 | 111,328,912 |
| SPLG | 78,042 | 2,368,580 |
| SRG | 2,118,566 | 242,022,318 |
| SFG | 25,915 | 765,879 |
| SCG | 1,865 | 28,915 |
| **All family records** | **16,894,061** | **1,536,222,895** |

The largest absolute residual across trace, orthogonality and product tests was below `1e-14`. The numerical acceptance threshold is `1e-9`. The exact class-algebra checker has explicit input bounds and signed 128-bit intermediate arithmetic. The claim is restricted to the documented parent tables and indices.

## Rebuild without cached proposals

Copy just `spinenum/` and `data/parents/` to an empty directory and run `python -m spinenum --gp --matrices --representatives` with the requirements installed. Add `reference/` only if using `--check`. The generated catalogue does not depend on any expected count, archived spin operation library or material dataset.
