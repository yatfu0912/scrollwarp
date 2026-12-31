# Sampling labels through a bent registration

A label volume has discrete classes. Interpolating class IDs can invent a class.
Instead, for each output voxel, ScrollWarp finds the nearest cell in the source
volume and copies its value. The acceleration concerns only the choice of cell.

## Direction and grid placement

The [volreg schema](https://github.com/ScrollPrize/villa/blob/9ee16ebed686ee367225fb700c64758f603a9459/foundation/volume-registration/pipeline/volreg/cores/transform_schema.json)
uses level-zero XYZ points. For labels in the fixed volume and an output on the
moving grid, evaluate the **forward** moving-to-fixed map. In the opposite
direction, use the inverse affine plus the separately fitted inverse correction.
A nonlinear file lacking that correction is rejected for reverse sampling.
Even a stored reverse fit can have round-trip error.

Array coordinates and public grid arguments use ZYX. Along an axis with
block-reduction factor $s$, cell $i$ represents level-zero position
$(i+1/2)s-1/2$. Apply the map in level-zero space, convert back to the source
level, then round with $\lfloor v+1/2\rfloor$. This assumes block-centred
pyramids with a shared level-zero origin. Cropped label arrays need the
corresponding source origin. For grids with different placements, supply
coordinates in the correct frame before sampling.

## Which cells need the full spline?

[vivogf's discussion in Villa #3213](https://github.com/ScrollPrize/villa/issues/3213)
describes a first-order local map with a tangent remainder test. It motivated
the rounding check here. ScrollWarp uses a **second-order** local map, treats
nearby control points separately and bounds the remaining cubic error.

For a level-zero point $p$, normalize $u=(p-c)/s_{fit}$. The file stores a global
affine $M$, a polynomial $A$ and vector weights $w_i$ at normalized controls $c_i$.
The point map is

$$
F(p)=M[p,1]^T + A^T[1,u]^T - \sum_i w_i\|u-c_i\|.
$$

Write $u=u_0+h$ about a tile centre. Let $\rho=\|h\|$, let $R$ be the maximum
$\rho$ over the tile and put $d_i=\|u_0-c_i\|$. Evaluate any term with $d_i\leq 2R$
directly, including a control at the centre. For every other control, with
$e_i=(u_0-c_i)/d_i$, expand its distance as

$$
d_i+e_i\cdot h+\frac{\|h\|^2-(e_i\cdot h)^2}{2d_i}.
$$

These terms collapse to one polynomial per output component. For the distance
along a unit-speed line, let $r$ be the distance from a point on that line to a control
and $a$ the cosine between the radial and travel directions. The third
derivative is $-3a(1-a^2)/r^2$. Its magnitude is at most
$2/(\sqrt{3}(d_i-R)^2)$ anywhere on the evaluation segment, since
$r\ge d_i-R$. Taylor's theorem then bounds the absolute error in component $j$
in level-zero source voxels by

$$
E_j=\frac{\rho^3}{3\sqrt{3}}\sum_{i:d_i>2R}\frac{|w_{ij}|}{(d_i-R)^2}.
$$

Divide $E_j$ by the source step for that axis and add a floating-point margin.
If the resulting interval reaches a half-integer on **any** axis, recompute
the complete point in float64 before rounding. The real-arithmetic remainder
bound is analytic. The additional floating-point guard (at least $10^{-7}$
source cells plus a term scaled by coefficient magnitudes) is a heuristic.
For unusual fits or near-ties, compare against
`method="dense"` and the [upstream evaluator](https://github.com/ScrollPrize/villa/blob/9ee16ebed686ee367225fb700c64758f603a9459/foundation/volume-registration/pipeline/volreg/cores/deformable.py).

For a tile with no distant controls or more than 16 near controls the default
is dense evaluation. With over 2,048 controls and over 4,096 output cells in
a tile, the algorithm bisects the longest physical side and retries each
half when the pending cell-control evaluations exceed $2^{24}$. The
dense path reuses a 16 MiB distance buffer, or one row if a single row is
larger. The optional C++ loop and NumPy implementation share the same
coefficients and the same SciPy fallback. The reported full count measures
individual cells that needed a complete spline evaluation.

Index agreement checks the implementation of a supplied registration. It does
not establish label accuracy, sheet identity or training improvements.
