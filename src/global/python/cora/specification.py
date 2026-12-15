"""specification - what a system must (not) do: sets of states and temporal logic

`Specification` checks a reachable set or a trajectory against a safe or an unsafe set; `Stl`,
`StlExpr` and `StlInterval` are signal temporal logic formulas and their time intervals.
`Kleene` and `FourValued` are three- and four-valued truth values, `PointSegmentSignal`,
`KleeneSignal`, `FourValuedSignal`, `FiniteSignal` and `FiniteKleeneSignal` signals of them,
`TentativeKleeneSignal` and `FiniteKleeneSignalBuilder` collect observations of a value, and
`AtomicProposition` is a set of states in some locations.

    from cora.specification import Specification

    spec = Specification.unsafe_set(unsafe)
    safe = spec.check(R.time_interval)

See also: cora.dynamics, cora.sets
"""

# Authors:       Claude Sonnet 5.5
# Written:       07-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

from ._cora import (
                    AtomicProposition,
                    FiniteKleeneSignal,
                    FiniteKleeneSignalBuilder,
                    FiniteSignal,
                    FourValued,
                    FourValuedSignal,
                    Kleene,
                    KleeneSignal,
                    PointSegmentSignal,
                    Specification,
                    Stl,
                    StlExpr,
                    StlInterval,
                    TentativeKleeneSignal,
)
from ._home import adopt


__all__ = ["AtomicProposition", "FiniteKleeneSignal", "FiniteKleeneSignalBuilder", "FiniteSignal",
           "FourValued", "FourValuedSignal", "Kleene", "KleeneSignal", "PointSegmentSignal",
           "Specification", "Stl", "StlExpr", "StlInterval", "TentativeKleeneSignal"]

adopt(__name__)

# ----------------------------------------  END OF CODE  ----------------------------------------- #
