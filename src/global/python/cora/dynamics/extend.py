"""extend - algorithms written in Python, run by the systems like the built-in ones

A prototype of a reachability algorithm registers itself for a system and an operation; the
system then runs it for its name, after the problem checks of the built-in algorithms, and the
result is a cora.dynamics.ReachSet like theirs (so cora.plotting.plot draws it). It may use every
public building block (sys.correction_matrix_state, sys.expm_remainder, Zonotope.linear_map, ...).

    @cora.dynamics.register_algorithm(cora.dynamics.LinearSys, "my_euler")
    def my_euler(sys, problem, time_step=0.1):
        ...                          # problem.initial_set, problem.input_set, problem.t_final
        return cora.dynamics.ReachSet(time_interval=[...], time_point=[...])

    R = sys.reach(initial_set=X0, t_final=1.0, alg="my_euler", time_step=0.05)

The keywords that are not fields of the problem go to the function as its options. The function
is kept in the registry of the library, with the algorithms of C++: cora.choices(LinearSys.reach,
"alg") lists it, cora.help(LinearSys.reach, "alg", "my_euler") shows its options.
"""

# Authors:       Claude Sonnet 5.5, Claude Opus 5.5
# Written:       02-November-2026
# Last update:   09-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import inspect
import os
from typing import Any, Callable, TypeVar

from .. import _cora


Function = TypeVar("Function", bound=Callable[..., Any])


def register_algorithm(system: type, name: str, operation: str = "reach",
                       replace: bool = False) -> Callable[[Function], Function]:
    """A decorator: registers the function as the algorithm `name` of system.operation, in the
    registry of the library (cora.choices and cora.help list it; replace=True replaces an own one
    of the name). Its keywords after (sys, problem) are its options."""
    def register(function: Function) -> Function:
        _cora._register_algorithm(system.__name__, operation, name, function,
                                  _description(function), _options(function), _source(function),
                                  replace)
        return function
    return register


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

def _description(function):
    """The first line of the docstring of the function; "" without one."""
    doc = inspect.getdoc(function) or ""
    return doc.split("\n\n")[0].replace("\n", " ")


def _options(function):
    """The options of the function, its parameters after (sys, problem): name, type, default,
    description."""
    out = []
    for p in list(inspect.signature(function).parameters.values())[2:]:
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        hint = p.annotation if p.annotation is not p.empty else (
            type(p.default) if p.default is not p.empty and p.default is not None else None)
        kind = getattr(hint, "__name__", str(hint)) if hint is not None else "object"
        default = "" if p.default is p.empty else repr(p.default)
        out.append([p.name, kind, default, ""])
    return out


def _source(function):
    """The file and line of the function, "my_file.py:12"."""
    code = getattr(function, "__code__", None)
    if code is None:
        return "Python"
    return os.path.basename(code.co_filename) + ":" + str(code.co_firstlineno)

# ----------------------------------------  END OF CODE  ----------------------------------------- #
