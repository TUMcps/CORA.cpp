"""sets - every set class of the package and the functions on sets

Every set class and the operations on sets live here: `Zonotope`, `Interval`, `Polytope`, ... and
`plus`, `contains`, `intersect`, `unite`, `cart_prod`, `convex_hull`, `is_intersecting`, `isequal`,
`generate_random`. A set class is immutable. A Python subclass of `ContSet` and a pair registered
with `register_binary` work like the built-in ones; `cora.register` names an own method, such as an
order reduction.

    from cora import Tensor
    from cora.sets import Zonotope, contains

    Z = Zonotope(Tensor([1, 0]), Tensor.eye(2))
    contains(Z, Tensor([1.5, 0.5]))

See also: cora.dynamics, cora.specification, docs/naming.md
"""

# Authors:       Claude Sonnet 5.5
# Written:       07-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

from ._cora import (
    Capsule,
    ConPolyZono,
    ContSet,
    ConZonotope,
    Ellipsoid,
    EmptySet,
    Fullspace,
    Interval,
    LevelSet,
    Polygon,
    PolyLevelSet,
    Polytope,
    PolyZonotope,
    ProbZonotope,
    SpectraShadow,
    Taylm,
    ZonoBundle,
    Zonotope,
    Zoo,
    binary_pairs,
    cart_prod,
    contains,
    convex_hull,
    generate_random,
    intersect,
    is_intersecting,
    isequal,
    plus,
    register_binary,
    unite,
)
from ._home import adopt


__all__ = [
    "Capsule", "ConPolyZono", "ConZonotope", "ContSet", "Ellipsoid", "EmptySet", "Fullspace",
    "Interval", "LevelSet", "PolyLevelSet", "PolyZonotope", "Polygon", "Polytope", "ProbZonotope",
    "SpectraShadow", "Taylm", "ZonoBundle", "Zonotope", "Zoo",
    "binary_pairs", "cart_prod", "contains", "convex_hull", "generate_random", "intersect",
    "is_intersecting", "isequal", "plus", "register_binary", "unite",
]


adopt(__name__)

# ----------------------------------------  END OF CODE  ----------------------------------------- #
