# Reading the output

Each run creates a fresh output folder. The command never overwrites an existing result.

## Count table

`counts.csv` has one row for each selected family, ordinary parent and translation index, even when no orbit survives. The full sweep has 4,932 rows. `D` is real-space dimension and `p` is periodic rank. `raw` counts admissible character multisets before affine reduction. `collinear`, `coplanar` and `noncoplanar` count orbits after reduction. Their sum gives `orbits`.

`summary.json` records the selection, character-table statistics, checks performed, timing and file digests. A run with `--check` reads the reference data only after all requested profiles have been constructed. A run with `--matrices` reports the maximum absolute error over trace, orthogonality and ordered-product tests.

## Exact representatives

Use `--representatives` to write `orbits.jsonl.gz`. Each line contains one count row and the following fields.

| Field | Meaning |
| --- | --- |
| `periodic_axes` | Zero-based coordinate indices for the translation lattice |
| `R`, `t12` | Ordinary parent section in the parent primitive frame, with translation numerator in twelfths |
| `blocks` | One entry per invariant lattice, including empty ones |
| `blocks[].H` | Column Hermite matrix in periodic coordinates. Its determinant is the index |
| `blocks[].lifts` | Integer parent translations representing the cosets modulo the columns of H |
| `blocks[].e` | Cyclotomic order for the coefficient arrays |
| `blocks[].classes` | Local conjugacy class index for every finite element |
| `blocks[].characters` | Eligible real characters, indexed by block part, class, and increasing power of the primitive root |
| `blocks[].representatives` | One selected multiset per affine orbit whose chosen lattice is this H |
| `parts` | Zero-based irreducible block indices, with repetitions |
| `d` | Dimension of the moment span |
| `it` | Point index. The order of the spin image is `ik * it` |
| `orbit_size` | Number of candidates in this affine orbit, including other lattices |
| `kernel` | Zero-based elements of the spatial kernel in the finite quotient |

For finite element `a`, set `i,j = divmod(a, ik)`. Its spatial part is `R[i]` with translation `t12[i] / 12` plus `lifts[j]` on the periodic axes only. The matrix acts on columns. SRG has period along z, SFG and SCG along x. In SLG the third coordinate is nonperiodic. Layer and rod rotations can act on the transverse coordinates even though those coordinates have no independent lattice translations.

For a representative with part list `parts`, add its exact component coefficient arrays first. For element `a`, select class `classes[a]`, then evaluate at $\zeta_e=\exp(2\pi i/e)$ if a numerical value is needed. Equality to the dimension is tested in the coefficient ring before numerical evaluation. The sum of `orbit_size` across all blocks equals `raw`.

## One example in Python

Run from the checkout root. The example calculates the chosen spin matrices and expands the spatial lifts of the 38th archived representative of Pbcn at index 8. The regression suite and analytic calculation identify this particular entry with `60.1.8.73`. Do not extrapolate a general naming rule from this ordinal.

~~~python
from spinenum.core.realize import Realizer
from spinenum.core.tables import Tables
from spinenum.sweep import census_rows

counts, spatial, blocks = next(census_rows(["SSG"], 60, [8], Tables()))
block, rep = [(b, row) for b in blocks for row in b.rows][37]
realizer = Realizer(block.T, block.e, block.classes, block.chars)
U, kernel, order, trace_error, orth_error = realizer.build(
    rep["parts"], rep["d"], counts["ik"] * rep["it"]
)
for a in range(3):
    i, j = divmod(a, counts["ik"])
    t12 = spatial["t12"][i].copy()
    for axis, q in zip(spatial["periodic_axes"], block.lifts[j], strict=True):
        t12[axis] += 12 * int(q)
    print(a, spatial["R"][i], t12, U[a], kernel[a])
~~~

`U` acts on the observed span. For collinear order its sign lifts to two branches of the transverse orthogonal group, parametrized by an angle. For coplanar order both normal signs are allowed. See `spin_representatives` in [realize.py](../spinenum/core/realize.py). All matrix and orbit indices depend on the chosen section and ordering. A global orthogonal spin change must be applied consistently to every operation and observable.
