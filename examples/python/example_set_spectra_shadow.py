"""example_set_spectra_shadow - spectrahedral shadows and what is computed with them

The solutions of a linear matrix inequality: an ellipse cut by a polytope, the hull with a segment
and an image of it are again such sets, and exact. A solution shows that a point is in the set.

Syntax:
          PYTHONPATH=build python examples/python/example_set_spectra_shadow.py

Outputs:
          the sizes of the sets and whether two points solve the inequality

See also: example_linear_prob_01
"""

# Authors:       Claude Opus 5.6
# Written:       27-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Adrian Kulmburg
# CORA: examples/contSet/example_spectraShadow.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import numpy as np

from cora.sets import Ellipsoid, Polytope, SpectraShadow, Zonotope


# Sets --------------------------------------------------------------------------------------

E = Ellipsoid(np.zeros(2), np.array([[4.0, 1.0], [1.0, 1.0]]))
P = Polytope(np.array([[1.0, 1.0]]), np.array([1.0]))
segment = Zonotope(np.array([3.0, 2.0]), np.array([[0.5, 0.0]]))


# Operations --------------------------------------------------------------------------------

# the ellipse cut by the halfspace x1 + x2 <= 1; the variables are the point three times
cut = SpectraShadow(E).intersect(SpectraShadow(P))
print("the cut:", cut.num_generators, "variables, matrices of size", cut.A.shape[1])
for x in ([-1.0, 0.0], [1.5, 0.5]):
    M = cut.A[0] + np.tensordot(x + x + x, cut.A[1:], axes=1)
    print(x, "is in it:", bool(np.linalg.eigvalsh(M).min() >= -1e-9))

# the hull with a segment, and its image on a line
hull = cut.convex_hull(SpectraShadow(segment))
image = hull.linear_map(np.array([[1.0, -1.0]]))
print("the image of the hull: dimension", image.dim, "-", image.num_generators, "variables")

# example completed

# ----------------------------------------  END OF CODE  ----------------------------------------- #
