"""alg - the built-in algorithms of the systems' operations, as classes

One class per algorithm, named as in C++ (alg::Standard is alg.Standard), built from its options
by keyword; an unknown option is refused with the closest name, and the values are checked when
the system runs it. The object is the second argument of an operation:

    from cora.dynamics import alg

    R = sys.reach(problem, alg.Standard(time_step=0.01))
    R = sys.reach(problem, alg="standard", time_step=0.01)        # the same, by name

cora.choices(LinearSys.reach, "alg") lists the algorithms of an operation with their options.

See also: cora.dynamics.register_algorithm, cora.help
"""

# Authors:       Claude Opus 5.5
# Written:       09-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

from .._cora import alg as _alg

# the classes of the compiled module, seen by the type checkers
from .._cora.alg import *  # noqa: F403


__all__ = sorted(name for name, value in vars(_alg).items() if isinstance(value, type))

# ----------------------------------------  END OF CODE  ----------------------------------------- #
