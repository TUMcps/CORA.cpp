"""sets - every set class of the package and the functions on sets

Every set class and the operations on sets live here: `Zonotope`, `Interval`, `Polytope`, ... and
`plus`, `contains`, `intersect`, `unite`, `cart_prod`, `convex_hull`, `is_intersecting`, `isequal`,
`generate_random`. A set class is immutable. A Python subclass of `ContSet` and a pair registered
with `register_binary` work like the built-in ones; `register_reduction` names an own order
reduction.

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

from . import _cora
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
from ._help import _description, _source
from ._home import adopt


__all__ = [
    "Capsule", "ConPolyZono", "ConZonotope", "ContSet", "Ellipsoid", "EmptySet", "Fullspace",
    "Interval", "LevelSet", "PolyLevelSet", "PolyZonotope", "Polygon", "Polytope", "ProbZonotope",
    "SpectraShadow", "Taylm", "ZonoBundle", "Zonotope", "Zoo",
    "binary_pairs", "cart_prod", "contains", "convex_hull", "generate_random", "intersect",
    "is_intersecting", "isequal", "plus", "register_binary", "register_reduction", "unite",
]


def register_reduction(name, replace=False):
    """A decorator: registers f(Z, order) as the order reduction `name` of Z.reduce(name, order).

    f returns a zonotope that contains Z with at most order * n generators. Its dimension and its
    number of generators are checked, not that it contains Z: a result made with it is only as
    right as f. reach keeps its built-in reduction, which is part of its proof.

        @cora.sets.register_reduction("my_box")
        def my_box(Z, order): return Z.interval().zonotope()
        Zred = Z.reduce("my_box", 1)

    replace=True replaces an own reduction of the name; a built-in one is never replaced.
    """
    def register(function):
        _cora._register_reduction(name, function, _description(function), _source(function),
                                  replace)
        return function
    return register


adopt(__name__)

# ----------------------------------------  END OF CODE  ----------------------------------------- #
