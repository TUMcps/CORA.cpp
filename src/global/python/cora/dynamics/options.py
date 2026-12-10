"""options - the options of an algorithm written in Python: their types and limits

An option of one's own algorithm is a parameter of its function after (sys, problem). Its annotation
gives the type that is checked (float takes an int, int refuses 2.5, str, bool); limits come only
from a type derived from Option or from an Option as the default, never from the name:

    def my_alg(sys, problem, time_step: TimeStep = 0.1, damping: float = Option(0.5, min=0, max=1),
               order: int = 2):

TimeStep, TaylorTerms, ZonotopeOrder, ... are the common options of the library, with the limits and
descriptions of C++ (common_options.h), so time_step=0 is refused with the message of the built-in
algorithms. The function receives the plain value, never the Option.

See also: cora.dynamics.register_algorithm, cora.dynamics.alg
"""

# Authors:       Claude Opus 5.5
# Written:       09-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

from .. import _cora


REQUIRED = object()


class Option:
    """An option with limits: Option(0.5, min=0, max=1) as the default of a parameter. Without a
    default (Option(min=0)) the option is required. A subclass (TimeStep) carries the limits of a
    common option and is used as the annotation: time_step: TimeStep = 0.1. A string option takes
    its choices with what each means: Option("auto", choices={"gen": "generators", ...})."""

    #: The Python type of the value of a subclass (float or int); None: from the annotation.
    base = None
    #: The limits of a subclass: min, max, min_open, max_open, finite, example.
    limits = {}
    #: What the option means.
    doc = ""

    def __init__(self, default=REQUIRED, *, min=None, max=None, min_open=False, max_open=False,
                 finite=False, doc="", choices=None):
        self.default = default
        self.limits = {"min": min, "max": max, "min_open": min_open, "max_open": max_open,
                       "finite": finite}
        self.doc = doc
        # the choices as {name: description}; a list has no descriptions
        self.choices = dict(choices) if isinstance(choices, dict) else \
            ({c: "" for c in choices} if choices is not None else None)

    def __repr__(self):
        shown = {k: v for k, v in self.limits.items() if v not in (None, False)}
        default = [] if self.default is REQUIRED else [repr(self.default)]
        return "Option(" + ", ".join(default + [f"{k}={v!r}" for k, v in shown.items()]) + ")"


# The common options, with the limits of C++ -------------------------------------------------------

class TimeStep(Option):
    """The step size of the time discretization: positive and finite."""
    base = float
    limits = _cora._common_option("time_step")


class TaylorTerms(Option):
    """The order of the Taylor series: at least 1."""
    base = int
    limits = _cora._common_option("taylor_terms")


class ZonotopeOrder(Option):
    """The order the sets are reduced to: at least 1."""
    base = int
    limits = _cora._common_option("zonotope_order")


class TensorOrder(Option):
    """The order of the Taylor expansion of the linearization error: 2 or 3."""
    base = int
    limits = _cora._common_option("tensor_order")


class ErrorOrder(Option):
    """The order of the set that the Hessian maps (tensor_order 3)."""
    base = int
    limits = _cora._common_option("error_order")


class IntermediateOrder(Option):
    """The order of the set of the error (tensor_order 3)."""
    base = int
    limits = _cora._common_option("intermediate_order")


class KrylovError(Option):
    """The tolerance of the error bound of a Krylov subspace: nonnegative and finite."""
    base = float
    limits = _cora._common_option("krylov_error")


class MaxIterations(Option):
    """The most iterations: at least 1."""
    base = int
    limits = _cora._common_option("max_iterations")

# ----------------------------------------  END OF CODE  ----------------------------------------- #
