"""options - what a type checker sees of the options of an algorithm written in Python

The function of an algorithm receives the plain value, so for a type checker TimeStep is a float
and ZonotopeOrder an int, and an Option as a default is any value: def my_alg(sys, problem,
time_step: TimeStep = 0.1, damping: float = Option(0.5, min=0, max=1)) type-checks. The checks of
the values are made at run time by options.py.

See also: cora.dynamics.register_algorithm
"""

# Authors:       Claude Opus 5.5
# Written:       09-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

from typing import Any

REQUIRED: object

def Option(default: Any = ..., *, min: float | None = None, max: float | None = None,
           min_open: bool = False, max_open: bool = False, finite: bool = False, doc: str = "",
           choices: Any = None) -> Any:
    """An option with limits as the default of a parameter (see options.py)."""

TimeStep = float
TaylorTerms = int
ZonotopeOrder = int
TensorOrder = int
ErrorOrder = int
IntermediateOrder = int
KrylovError = float
MaxIterations = int

# ----------------------------------------  END OF CODE  ----------------------------------------- #
