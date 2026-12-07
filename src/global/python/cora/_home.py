"""_home - gives the classes and functions of the compiled module the module they are public in

The compiled module `cora._cora` is flat. Each public module (`cora.sets`, `cora.dynamics`, ...)
imports its names from it and calls `adopt`, so that `repr`, `help()`, pickle and error messages say
`cora.sets.Zonotope` and not `cora._cora.Zonotope`.
"""

# Authors:       Claude Sonnet 5.5
# Written:       07-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import inspect
import sys
import types


def adopt(module_name, names=None):
    """Sets `__module__` of the compiled classes and functions in `names` (default: `__all__`) of
    the module to its name; modules, constants and what Python defines itself stay as they are (a
    Python class or function keeps the file it is written in, which stands inside the module's
    package)."""
    module = sys.modules[module_name]
    for name in module.__all__ if names is None else names:
        thing = getattr(module, name, None)
        compiled = inspect.isbuiltin(thing) or (inspect.isclass(thing) and _is_compiled(thing))
        if compiled and not isinstance(thing, types.ModuleType):
            thing.__module__ = module_name


def torch_only(module_name, names):
    """The `__getattr__` of a module whose `names` need a build with libtorch: reading one of them
    without it raises `cora.errors.Install` (an ImportError) that says so."""
    def module_getattr(name):
        if name in names:
            from .errors import Install
            raise Install(f"{module_name}.{name} needs a build of CORA.cpp with libtorch "
                          "(CORACPP_TORCH=ON) and the torch package of Python")
        raise AttributeError(f"module {module_name!r} has no attribute {name!r}")
    return module_getattr


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

def _is_compiled(cls):
    """Whether a class comes from the compiled module (pybind11 made it)."""
    return cls.__module__.startswith("cora._cora")

# ----------------------------------------  END OF CODE  ----------------------------------------- #
