# Commensurate indices beyond the numbered release

The published catalogue ends at $n=i_k=12$. The Python API uses [the finite character algorithm](method.md) for that range. It uses a second, exact enumeration of planar phases for larger $n$. This method already applies for $n>8$, which provides an overlap for comparison. The implementation is in [extension.py](../spinenum/extension.py).

## 1. Why the plane is intrinsic

Write $T_0=\mathbb Z^p$, $A=T_0/T_m$, $P=G_0/T_0$ and $q=|P|$. We classify the action on the real span $W$ of the ordered moments, with $1\le d=\dim W\le3$. The action of $A$ is faithful by definition of $T_m$.

The commuting orthogonal operators of $A$ are simultaneously diagonalizable over the complex numbers. If all eigencharacters are real then they are signs. This gives at most $2^d\le8$ different joint sign patterns. For $n>8$ a complex conjugate pair is necessary and there is room for exactly one such pair. Its real plane is invariant under the parent group because conjugation permutes the translation weights. A remaining line, when present, is invariant as well.

The plane character is

$$
\lambda(v) = \exp(2\pi i\, k v/n),\qquad k\in(\mathbb Z/n)^p.
$$

Here $k$ is an internal translation weight. Electronic Bloch coordinates are a different variable. Let $h=\gcd(n,k_1,\ldots,k_p)$ and $m=n/h$. The cyclic plane image has order $m$. A sign on the additional line can at most double it. Hence $h=1$ or $2$. In dimension two we need $h=1$.

In dimension three let $\ell$ denote the line weight modulo two. The signs which factor through the cyclic plane image are the zero weight and, for even $m$, $(k/h)\bmod 2$. For $h=1$ we require a factored sign. For $h=2$ we require an independent sign. These alternatives give precisely

$$
T_m=\{v\in T_0:\ kv=0\bmod n,\quad\ell v=0\bmod2\},
\qquad [T_0:T_m]=n .
$$

The line condition is omitted in dimension two. The intersection is computed by successive integer kernel bases followed by column Hermite normal form. A simple stress case is a primitive triclinic parent with $n=16$. Both a cyclic image and an order-eight rotation with an independent sign occur.

## 2. Solve the parent relations including their translation carries

Choose the same parent section $r_i=(R_i,t_i)$ as the catalogue. Put $r_i r_j=T_{c_{ij}} r_{ij}$ with $c_{ij}=t_i+R_it_j-t_{ij}$ expressed on the periodic primitive axes. The finite matrices act on columns. A planar isometry of the spin plane acts by $z\mapsto e^{2\pi i\theta_i}z$ or by $z\mapsto e^{2\pi i\theta_i}\bar z$ according to $\epsilon_i=\pm1$. The latter conjugation refers to the classical spin plane. The electronic antiunitary flag instead uses the determinant of the full spin operator.

The necessary and sufficient equations are

$$
\begin{aligned}
\epsilon_{ij} &= \epsilon_i\epsilon_j, &
k R_i &\equiv \epsilon_i k\pmod n,\\
\theta_i+\epsilon_i\theta_j-\theta_{ij} &\equiv k c_{ij}/n\pmod1,\\
\ell R_i &\equiv\ell\pmod2, &
b_i+b_j-b_{ij}&\equiv\ell c_{ij}\pmod2 .
\end{aligned}
$$

The last line applies only in dimension three. These relations define the action on every element $T_v r_i$, including screws and glides. They also establish sufficiency by multiplying two general elements.

1. Enumerate the orientation characters of $P$ and the sign actions of $G_0$ by a generating set, propagate them through a product tree and check the whole table.
2. Solve the modular weight constraints on the generators by Smith decomposition, keeping one of $k$ and $-k$.
3. Generate the positive subgroup $\ker\epsilon$. If $r_i$ has order $a$ in $P$ and $r_i^a=T_w$ in the space group, then $a\theta_i=kw/n$ modulo one. Enumerating the $a$ solutions for each positive generator is exhaustive. Since $a$ divides $q$, all relevant angles have denominator dividing $nq$.
4. If a reflection exists, a common planar rotation sets its first angle to zero. The other negative elements are in this reflection's coset. Propagate all angles and verify every product. The resulting `extension.angle` stores integer numerators in turns over $nq$. The line, when present, uses `extension.ell` and `extension.sign` in half turns.

This step uses integers. Sine and cosine only enter when returning operation matrices.

## 3. Remove duplicate choices

The unique non-real plane means that a spin equivalence preserves the plane and its orthogonal complement. On the plane the remaining freedom is a common rotation and conjugation. Fixing the first reflection angle removes the rotation. If there is no reflection that rotation acts trivially. Replacing $(k,\theta)$ with $(-k,-\theta)$ removes conjugation. The line has no further conjugation freedom.

Use the same allowed spatial normalizer generators as the finite-law calculation. If a normalizer sends $T_vr_i$ to $T_{Mv+c_i}r_{\pi(i)}$, then

$$
k'=k M^{-1},\qquad
\theta'_{\pi(i)}=\theta_i-k'c_i/n,\qquad
\ell'=\ell M^{-1},\qquad b'_{\pi(i)}=b_i-\ell'c_i .
$$

Apply the moduli above and the common spin normalization again. Taking the connected orbits of these permutations accounts for lattice changes and origin shifts jointly. Distinct affine orbits remain separate, even if their abstract image groups are isomorphic.

For a symmorphic scalar action on $p\ge2$ periodic axes, every determinant-one integral basis change is allowed. The primitive weights modulo $m$ form a single orbit, with $J_p(m)/2$ elements after identifying the reflected pair. Here $J_p(m)=m^p\prod_{r\mid m,\ r\ {\rm prime}}(1-r^{-p})$. One can extend a primitive vector over each prime power to a determinant-one basis, combine the elementary operations by the Chinese remainder theorem and lift the elementary matrices to integers. For even $m$ the stabilizer of the fixed primitive weight acts transitively on the independent mod-two signs by elementary shears and basis changes on the remaining coordinates. For odd $m$ the mod-two action is unrestricted. The implementation keeps the multiplicity of these orbits, then applies the origin moves. This saves the explicit traversal of all primitive weights in the scalar case.

## 4. What the extension returns

- The local name `ext1/family/parent/ik/ordinal` is deterministic for this algorithm and parent convention. It stays separate from the registered four-number identifiers. `H`, `kernel`, `it`, `orbit_size`, ordered operations and the phase integers identify the computed representative.
- The group stays in its parent-aligned HNF magnetic frame. No historical international symbol, conventional generator order, ordinary-kernel identification number, material index or cross-family mapping is invented.
- Site orbits and moment subspaces follow from the actual stabilizers. The first Brillouin zone uses a compatible reference metric. For the space, layer and plane families the program looks for a unimodular conjugation of the full signed rotation set to a registered template. A successful match transports k labels and path coordinates back to the HNF frame. This is a finite basis search. If it does not certify a match, `bz["matched"]` is false and only the origin is named. Explicit magnetic k vectors remain usable.
- The electronic solver constructs the little group and its factor system from the actual lifts. The collinear electronic sectors apply only in the numbered range, since a faithful sign action cannot have large translation image.
- The group multiplication rule is evaluated on requested pairs. Asking for the whole `operations.product` or a matrix table materializes dense arrays. The number of admissible weights, matrix order, memory, integer range and runtime limit practical jobs. Large batches should be partitioned by family, parent and index. No conclusion follows about irrational spirals or incommensurate order.

## 5. Reproduce the checks

Run from a source checkout with dependencies installed. The first command compares the two methods on all 411 parents. The second computes independent finite character tables without importing the frozen proposals. It diagonalizes the class algebra, reconstructs root multiplicities on each cyclic subgroup and performs the same integral certification before comparing. The last command is a separate PARI/GP replay and requires `gp`.

~~~sh
python -m tools.check_extension
python -m tools.check_extension --ik 13 14 15 16
python -m tools.check_extension --gp --family SSG --parent 60 --ik 13 14 16 20 25
~~~

The comparator recovers the weights and section phases from the independent real action. It checks the HNF lattice, every trace on the common section, the kernel, the point index and orbit size, with a bijection on affine orbits. See [validation](validation.md) for the measured scope.
