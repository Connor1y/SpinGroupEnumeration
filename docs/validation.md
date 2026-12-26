# Provenance and verification

The portable package implements the discrete enumeration underlying the six-family review release `six-20261225.2`. It takes ordinary spatial parents, recomputes the affine action and generates the spin groups. The web reader, material identification project and historical catalogues are separate.

## Inputs

| Resource | Source and use |
| --- | --- |
| [Bulk parents](../spinenum/data/parents/bulk.json) | The archived census selected the first Hall setting per international space-group number in spglib 2.6.0. The input includes the conventional operations and the integral conventional-to-primitive change. The loader checks the primitive section and centring multiplicities. |
| [Layer parents](../spinenum/data/parents/film.json) | The 80 ordinary primitive sections used in the layer enumeration, extracted from the historical parent registry. The loader checks the group law, the signed normal and the plane subset. Neither parent file contains spin-group rows or a stored list of normalizer moves. |
| [One-period parents](../spinenum/data/parents/axial) | Crystalline.jl rotation, translation, generator and group tables, with source object identifiers in [manifest.json](../spinenum/data/parents/axial/manifest.json). The code parses the data without executing Julia. A second set of general positions comes from PyXtal 1.1.5. The ordinary rod operations must agree for all 75 parents. |
| [Character proposals](../spinenum/data/characters/proposals.tsv.gz) | The 7,380 distinct regular-action tables regenerated with PARI/GP 2.17.2. Each compressed line contains a lookup key, one tab and a JSON array of cyclotomic order, class labels, indicators and coefficients. The checker validates the arrays against the multiplication law before first use and compares the full law on reuse. |
| [Counts](../spinenum/reference/counts.csv) and [profile hashes](../spinenum/reference/profiles.sha256) | Independent regression targets derived from the earlier bulk, film, rod and native lower-dimensional enumerations. The census CLI reads them for the optional final comparison. The Python API verifies the ordered fingerprint before binding any website identifier. The sources of the count tables are recorded by digest in [inputs.json](../spinenum/reference/inputs.json). |

The original PyXtal wheel used for the two axial inputs had SHA-256 `da846e8708659b1744c4140569ef76538113cda37d9415a1f211e7df8d1294cb`. The two symbol sources have typographic differences for rods 7 and 75. Their stored spatial operations agree. Relevant third-party notices are in [licenses](../licenses). No third-party source is fetched by the runner.

## What is compared

Each reference digest covers a single JSON object with keys sorted, ASCII escaping, and commas and colons as separators without whitespace. It includes the full spatial section, lattice order, translation representatives, conjugacy classes, exact low-degree character coefficients, ordered representatives, kernels, orbit sizes, point indices and counts. It excludes timestamps and floating-point matrices. The key in the second field is `family/parent/ik`.

A digest mismatch after counts match can be caused by a different section, a changed representation order or another legitimate choice of representative. Inspect the full character and affine transport before using identifiers. Do not replace a reference file to silence that failure.

The original comparison also ran an independent traversal with a different ordering of Hermite forms and irreducible characters. It reproduced all affine orbits and selected a different representative in 25,539 space, 4,057 layer and 547 plane records. Restoring the historical traversal recovered the original ordered records across all six catalogues. No web data or name lookup enters that selection.

## Full-run checks

The tested system used Python 3.12.7, NumPy 2.4.1, SymPy 1.14.0, mpmath 1.3.0, Apple Clang and PARI/GP 2.17.2. The original replay built two small native checkers with Apple Clang. The Python API now uses the portable verifier. Set `SPINENUM_NATIVE=1` for the optional C11/C++17 checker on a machine with signed 128-bit integer support. Keep assertions enabled. The pinned checks cover 26,335 bulk and 3,160 layer parent pairs, 158,330 complex characters across the distinct finite laws, and a separate native spectrum match for all 1,409 frieze and chain records.

| Family | Spin action matrices | Ordered products |
| --- | ---: | ---: |
| SSG | 12,755,737 | 1,179,708,291 |
| SLG | 1,913,936 | 111,328,912 |
| SPLG | 78,042 | 2,368,580 |
| SRG | 2,118,566 | 242,022,318 |
| SFG | 25,915 | 765,879 |
| SCG | 1,865 | 28,915 |
| **All family records** | **16,894,061** | **1,536,222,895** |

The largest absolute residual across trace, orthogonality and product tests was below `1e-14`. The numerical acceptance threshold is `1e-9`. The optional native class-algebra checker has explicit input bounds and signed 128-bit intermediate arithmetic. The portable verifier bounds integer operations and uses wider Python integers where required. The claim is restricted to the documented parent tables and indices.

## Rebuild without cached proposals

From the repository root run `python -m spinenum --gp --matrices --representatives` with PARI/GP on PATH. This deliberately bypasses the proposal input. Add `--check` to compare the independently generated profiles after enumeration.


## Numbered release in the Python package

Each group is regenerated first. A profile fingerprint gates all subsequent name, slot and basis lookup. The executable operates on numeric arrays and compressed JSON and has no runtime pickle input. Its ordinary parent choices, affine equivalence and the placement of each ordered representative are frozen separately from the electronic solver. The following checks used reference release `six-20261225.2`.

| Check | Scope | Result |
|---|---:|---|
| Names, parent, indices, spin dimension, placement | 299,729 records in 4,932 profiles | All matched |
| Finite operations after including the pure-spin branches | 19,157,380 | Same spatial operations, Seitz translations, spin actions and spinor signs. Maximum component error below 1.4 × 10⁻¹³ |
| Ordered international generator slots | 1,512,379 | Each index points into the correct spatial section. Magnetic shifts map to the stated conventional copies with maximum component discrepancy below 1.3 × 10⁻¹⁵ |
| Wyckoff orbits | 2,502,540 strata and 64,360,206 positions | Orbit and stabilizer counts passed. All site letters, multiplicities and stored spin-site names matched. The lower-dimensional check also compared affine points, ranks, fixed operation IDs and moment bases |
| Reciprocal records | 5,190,236 named positions and 4,472,844 bulk path segments | Ordered names and affine coordinates matched. Bulk path endpoints resolved against their versioned coordinate maps |
| Directed inter-family witnesses | 122,728 distinct endpoint pairs and 132,517 paths | Preserved direction, both bases, origin and operation permutation |
| Electronic representation templates | 117,240 bulk, 94,203 layer/plane, 63,024 one-period | All 274,467 matched at one actual use of each template, including 223,006 non-Γ cases |
| Full Pbcn profile, `ik=8` | 216 groups, 5,832 single and 5,832 double tables | All compared to the frozen site's resource handlers, with all ordered products checked |
| Group `60.1.8.73` | 27 positions, 54 tables, 390 electronic rows | All matched. Maximum character or multiplication discrepancy below 1.1 × 10⁻¹¹ |

Of the 216,716 bulk groups, 54,407 need a common orthogonal basis change on the generated spin representation. The conversion uses one intertwiner for the entire ordered set of operations. The site spinor convention was also compared on all 1,392 stored bulk spin elements. A changed setting that cannot carry the whole action is an error.

The electronic template comparison aligned the operations and lifts, then required a one-to-one assignment by the complete unitary character vectors, dimension and Wigner type. It covered 3,035,620 rows and their 276,861,587 small matrices. The largest character difference was `3.41e-8`, and the largest generator or orthogonality residual was `2.49e-8`. Direct all-pair tests in the Pbcn slice had maximum discrepancy below `2.75e-10`. Different local bases and row permutations are allowed. The template pass did not recompute every repeated use of a template in the database.

## Extension evidence

| Range | Profiles | Affine orbits | Ordered spatial operations compared |
|---|---:|---:|---:|
| 9–12, all six families | 1,644 | 121,293 | 10,338,134 |
| 13–16, all six families | 1,644 | 177,999 | 20,764,256 |
| 13, 14, 16, 20, 25, parent 60 in SSG, PARI/GP | 5 | 2,916 | 444,096 |

These are separate comparisons, with overlapping samples. The extension passed all orbit-size and kernel checks. In the 13–16 comparison the reference character proposal was calculated afresh for each distinct multiplication law and then checked exactly. An early mixed replay used the minimal cyclotomic conductor of a cached law and the exponent of a newly discovered law. For example, cyclic order 14 admits both seventh and fourteenth roots as field generators. The independent replay now uses a single exponent convention throughout, preventing invalid comparison of coefficients in different bases.

The index-13 counts are 29,786 SSG, 7,252 SLG, 467 SPLG, 6,150 SRG, 240 SFG and 30 SCG. The extension's named k strata were checked on the 533 distinct signed rotation sets at indices 13, 14 and 16. Every tested set matched a template and all 8,248 representative labels had the expected star sizes. These checks do not certify all possible higher indices.

## Rebuilding the small distribution

All compact inputs are included in the repository and the wheel. A reader needs no infrastructure or original website database to perform the calculations. Only maintainers regenerating the frozen conventions from the source snapshot need that snapshot. The builder validates its manifest and the individual inputs, and refuses an existing destination.

~~~sh
python -m tools.build_catalogue "$SNAPSHOT" build/conventions
python -m tools.build_zones "$SNAPSHOT" build/conventions/zones.zip
python -m tools.build_links "$SNAPSHOT" build/conventions/links.zip
python -m tools.check_catalogue
python -m unittest discover -s tests -v
~~~

`tools.check_catalogue` reads the installed package data. `tests/test_inputs.py` checks the tracked files against `SHA256SUMS`. To compare a regeneration, compare the JSON members inside each archive as well as the byte checksums, since DEFLATE output can differ across zlib versions. Running `python -m pip wheel . --no-deps` produces a pure-Python wheel containing these assets.

### Data and code notices

- `spinenum/data/sites/space.json` contains ordinary Hall site representatives and slots from the archived spatial table. `layer.csv` and the rod data use PyXtal input. The one-period checks also use the Crystalline.jl parent data. See the [spglib](../licenses/spglib-LICENSE), [PyXtal](../licenses/PyXtal-LICENSE) and [Crystalline.jl](../licenses/Crystalline-LICENSE.md) notices.
- Spin-lift, conventional generator, site and representation code adapts the project's existing scientific builders and preview readers for an installed package. The [FindSpinGroup notice](../licenses/FindSpinGroup-LICENSE) accompanies the adapted material. Upstream notices apply to the corresponding inputs and components.
- No material samples, deployment configurations, cluster archives or pre-generated electronic matrix database are needed or included.
