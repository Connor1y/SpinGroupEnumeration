# SpinGroupEnumeration

Enumerate commensurate spin groups from ordinary spatial parents and check the affine orbits. The six catalogues cover magnetic translation indices `1…12`. Each run can export the subgroup lattice, exact characters, spatial kernel and orbit size of every representative.

[Enumeration method](docs/method.md) · [中文说明](docs/zh.md) · [File formats](docs/formats.md) · [Inputs and verification](docs/validation.md)

| Family | Real space and periodic rank (D, p) | Parents | Before affine reduction | Collinear | Coplanar | Noncoplanar | Orbits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SSG · space | (3, 3) | 230 | 527,425 | 1,421 | 29,545 | 185,750 | 216,716 |
| SLG · layer | (3, 2) | 80 | 89,894 | 448 | 6,922 | 39,827 | 47,197 |
| SPLG · plane | (2, 2) | 17 | 8,387 | 63 | 729 | 2,737 | 3,529 |
| SRG · rod | (3, 1) | 75 | 40,540 | 319 | 6,490 | 24,069 | 30,878 |
| SFG · frieze | (2, 1) | 7 | 1,393 | 24 | 308 | 913 | 1,245 |
| SCG · chain | (1, 1) | 2 | 186 | 5 | 54 | 105 | 164 |

The 299,729 records carry family labels. Some lower-dimensional groups embed into higher-dimensional families. Keep the family with the parent number. All six families use three physical spin components. The three columns by configuration refer to the dimension of the span of the ordered moments.

## Start with one parent

Use a source checkout, Python 3.12, a C11 compiler and a C++17 compiler supporting `__int128`. The default run uses the bundled, independently checked character proposals. No FindSpinGroup installation, database server, network connection or cluster access is needed after installing the dependencies.

~~~sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m spinenum --family SSG --parent 60 --ik 8 --check --matrices --representatives
python -m spinenum.pbcn
~~~

For `Pbcn` the search visits 155 Hermite forms, finds 37 invariant lattices and retains 216 types on three lattices. The worked example matches 13,824 traces against a separate closed-form calculation, including the public example `60.1.8.73`. Its translation along c has trace `1 + √2`.

## Recompute the full census

~~~sh
python -m unittest discover -s tests -v
python -m spinenum --check --check-parents --matrices --representatives
~~~

Each command-line run creates a new directory under `build/` by default. Use `--output path` for an explicit fresh directory. The results include `counts.csv`, `summary.json` and, with `--representatives`, `orbits.jsonl.gz`. All checks require assertions. The executable rejects `python -O`.

To recompute every character proposal from the finite multiplication tables, install PARI/GP so that `gp` is on the path, then run the following command. It does not read `data/characters/`. The new proposals stay in the output directory.

~~~sh
python -m spinenum --gp --save-tables --check --check-parents --matrices --representatives
~~~

- `--check` compares counts and exact ordered orbit data for each selected family, parent and index against the archived reference. Reference files are read after enumeration.
- `--check-parents` tests inequivalence for the 230 space and 80 layer parent groups. The one-period solver separately verifies its ordinary-parent inputs.
- `--matrices` constructs the real action on the ordered spin span and verifies every ordered product, character, kernel and orthogonality condition. These are spin actions, distinct from electronic little-group representations.
- `--family` selects one catalogue. Add `--parent` to choose a parent in that catalogue and `--ik` to restrict the period. Run `python -m spinenum -h` for all options.

## Scope

The discrete census fixes the ordinary-parent list, handedness convention, translation-index bound and equivalence relation. It assumes access to sufficiently many distinguishable general-position orbits. A fixed material, a single site, continuous spin spirals and electronic band symmetries impose other questions.

The exported row order is a reproducibility convention. A database identifier additionally depends on the catalogue's naming and numbering rules. This repository excludes deployed databases, historical material runs, website assets, private paths and credentials.
