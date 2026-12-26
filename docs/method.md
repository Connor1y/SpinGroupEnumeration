# From ordinary parent groups to spin-group orbits

## Classification object

Let $G_0$ be the spatial projection with translation lattice $T_0\simeq\mathbb Z^p$. Set $M=T_m$ equal to the translations acting trivially on the span $W$ of all ordered moments. For nonzero order, $d=\dim W$ is 1, 2 or 3. The catalogue fixes $n=[T_0:M]$ and enumerates

$$
\left(M,[\rho]\right),\quad M\triangleleft G_0,\quad
\rho:G_0/M\longrightarrow O(d),\qquad
\ker\rho\cap(T_0/M)=\{1\}.
$$

For a fixed spatial operation, two spin lifts agree on all moments and hence on $W$. Composition gives the homomorphism. Its spatial kernel is $L_0$, with $L_0/M=\ker\rho$. The pure-spin complement fixes $W$ pointwise and acts by $O(3-d)$ on its orthogonal complement. Extending a lift on $W$ in all such ways recovers the full spin group.

Conversely, choose independent moment vectors on distinguishable free general-position orbits and transport them with $\rho$. Normality ensures compatibility with multiplication. The kernel condition makes the translation period exact. Generic positions and enough independent orbits are essential here. This construction does not claim that every class fits a prescribed material.

The quotient $G_0/M$ can be larger than any admissible spin point group. The subgroup required to have a faithful orthogonal action on the moment span is its image $G_0/L_0$. An impossible image contributes no accepted homomorphism. Rejecting the full finite quotient by a point-group lookup would discard valid classes.

## Lattices and the finite law

For $p=2,3$ use a column Hermite normal form $H$. For every parent rotation test $H^{-1}RH\in GL(p,\mathbb Z)$ by multiplying by the adjugate and testing divisibility. A layer keeps the signed action on its normal and never reduces that coordinate modulo a period. A plane uses the 17 layer parents whose normal action is trivial. A single period has only one lattice of index $n$.

Use primitive sections $(R_i,t_i)$ with translations in twelfths of the parent basis. Write an element as $T_v(R_i,t_i)$ and $k=ij$ for the product of point parts. The carry $c_{ij}=t_i+R_it_j-t_k$ is an integral translation. The quotient law is

$$
(i,v)(j,w)=(k,v+R_i w+c_{ij}\bmod M).
$$

The carry retains screws and glides. Reducing the translation modulo $T_0$ before forming this law changes the object. The first $n$ elements are the distinct translation cosets. The identity has index zero.

## Exact character calculation

The regular action supplies a finite permutation group to PARI/GP. A proposal contains class indices, Frobenius–Schur indicators and integer coefficient arrays in $\mathbb Z[x]/(\Phi_e(x))$. Both cached and freshly produced tables go through the same [class algebra check](../spinenum/core/centers.cpp). The checker reconstructs class products, verifies the central characters and checks inversion, degrees and Frobenius–Schur indicators. The class data must fit the actual multiplication table.

For real type retain the character. For complex type combine a character with its conjugate once. Quaternionic type has real dimension at least four and cannot enter this bound. Form multisets of real irreducible blocks of total dimension at most three, including repeated blocks. An element of an orthogonal representation is in its kernel exactly when its trace equals the dimension. Intersect the block kernels and require that only element zero survives among the first $n$ elements.

Real characters determine the isomorphism class of a real representation of a finite group. An invertible intertwiner between orthogonal actions gives an orthogonal intertwiner by polar decomposition. This implements equivalence by a single global spin basis. The kernel size also gives $i_t=|G_0/T_0|/|\ker\rho|$, so the image has order $n i_t$.

## Affine reduction

After fixing the parent setting, any remaining spatial equivalence belongs to its affine normalizer. It acts simultaneously on $M$ and the complete character. For an affine map $(A,s)$ compute the point permutation $\pi$ and the integral lift correction

$$
\ell_i=A t_i+(I-R_{\pi(i)})s-t_{\pi(i)}.
$$

The induced map sends $(i,v)$ to $(\pi(i),Av+\ell_i)$ in the destination quotient. Each applied map is checked to be a bijection preserving the multiplication table. The character is transported along that same map. Connected components under generating moves give the orbits. An arbitrary abstract automorphism of a quotient may have no affine lift.

The [normalizer calculation](../spinenum/periodic/affine.py) uses orientation-preserving bulk changes and the full in-plane integral convention for layers and planes. For a finite metric search the linear action permutes primitive extreme rays of the integral invariant metric cone. Its sum is positive definite, so the columns of an integral isometry admit explicit finite bounds. The scalar and monoclinic cases instead use elementary transformations or lifts of residues modulo two and generators of the level-two subgroup. Smith normal form solves the origin congruences, including the disconnected identity-linear branches. Directions in the common real kernel act trivially. Inner parent conjugations need no separate orbit edges.

For rods, the axial sign, transverse rotation and axial shift determine the action on the finite sections. The [one-period calculation](../spinenum/axial/geometry.py) retains handedness. It checks the induced character permutations for closure and independently counts their orbits by Burnside's formula. For frieze and chain groups, a [native calculation](../spinenum/axial/native.py) also constructs characters directly on the axial abelian subgroup with the optional reversing operation. A half-period origin change acts simultaneously on every reversing element. Comparison embeds both exact character lists into a common cyclotomic ring and matches entire orbits, including kernel type and orbit size.

## Why the representative convention matters

The group type is an orbit. To preserve the historical representative in ranks two and three, visit Hermite forms in diagonal and upper-entry order $(a,b,x,y,z)$, keep the first occurrence of each eligible real character in the certified proposal, then visit single blocks, one-plus-two blocks and the two and three sign-block multisets. The one-period convention instead sorts by the expanded character on the ordered element list. The same quotient can occur in both settings, so the cache stores both orders.

Two controls exercise the difference between missing and excessive identifications. For the inversion parent at index two, considering neither basis nor origin changes gives 14 collinear candidates. Origin changes alone give 7, linear changes alone give 2, and the complete action gives 1. In the threefold parent at index eight, the frequencies 1 and 3 remain distinct. Multiplication by 3 on an abstract cyclic quotient does not lift to a unimodular axial change.

## Limits of the evidence

The computation is finite for the specified parent tables and $1\le n\le 12$. Matrix construction uses floating-point arithmetic only after the exact lattice, kernel and character decisions. Its explicit numerical checks complement the classification argument. Higher indices require reconsidering arithmetic bounds, the set of parent cases and the numerical tests. No statement about incommensurate order follows from the counts.
