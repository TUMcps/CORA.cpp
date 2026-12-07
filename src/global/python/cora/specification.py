"""specification - what a system must (not) do: sets of states and temporal logic

`Specification` checks a reachable set or a trajectory against a safe or an unsafe set; `Stl`,
`StlExpr` and `StlInterval` are signal temporal logic formulas and their time intervals.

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

from ._cora import Specification, Stl, StlExpr, StlInterval
from ._home import adopt


__all__ = ["Specification", "Stl", "StlExpr", "StlInterval"]

adopt(__name__)

# ----------------------------------------  END OF CODE  ----------------------------------------- #
