"""_help - cora.help: what there is, and the choices of an argument

    cora.help()                                  # the overview
    cora.help("register")                        # how to register own methods
    cora.help("sets")                            # a namespace: its classes and constructors
    cora.help(Zonotope)                          # a class: its constructors, methods, ...
    cora.help(Zonotope, "methods")               # one group of a class
    cora.help(LinearSys.reach)                   # a function and the choices of its arguments
    cora.help(LinearSys.reach, "alg")            # the choices of one argument
    cora.help(LinearSys.reach, "alg", "krylov")  # one of them in detail
    table = cora.choices(LinearSys.reach, "alg") # the same table as an object: table["krylov"]

cora.help prints, cora.choices (_choices.py) returns. Both take a class, an instance, a function or
a bound method, or its name as a string ("LinearSys.reach", "cora.sets.Zonotope"); the texts are
written by the library (cora/global/help.h) with Python's calls. Neither is exported by `from cora
import *`.
"""

# Authors:       Claude Opus 5.5
# Written:       09-December-2026
# Last update:   13-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import inspect
import shutil
import sys

from . import _cora


class Help:
    """Prints what there is in cora: the overview, a topic, a namespace, a class, a function, or
    the choices of an argument (its tables are those of cora.choices).

    Syntax:
        cora.help()
        cora.help(name)
        cora.help(name, argument)
        cora.help(name, argument, entry)

    Inputs:
        name - a class, instance, function or bound method, or its name as a string
               ("Zonotope", "LinearSys.reach", "cora.sets", "register"); a method name that
               several classes have lists them
        argument - an argument with choices ("alg") or a group of a class ("methods",
                   "constructors", "properties", "operators") or namespace ("classes",
                   "functions"); optional
        entry - one entry of that table, in detail; optional

    See also: cora.choices
    """

    def __call__(self, name=None, argument=None, entry=None):
        """Prints the page (see the description of cora.help)."""
        print(_cora._help_text(_name_of(name), argument or "", entry or "", _width(), True), end="")

    def __repr__(self):
        return ('Type cora.help() for an overview, cora.help("Zonotope") for a class or function, '
                'or cora.help("LinearSys.reach", "alg") for the choices of an argument.')


help = Help()  # noqa: A001  cora.help, as Python's own help


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

def _width():
    """The columns of the terminal; 100 in a notebook or a pipe."""
    return shutil.get_terminal_size((100, 24)).columns


def _name_of(thing):
    """The name in the dot form that help takes, of a class, instance, function or string."""
    if thing is None:
        return ""
    if isinstance(thing, str):
        return thing
    if inspect.ismodule(thing) or inspect.isclass(thing):
        return thing.__name__
    if not callable(thing):
        return type(thing).__name__
    # a method bound to an instance or class of the package, else one found in a class (a compiled
    # method taken from its class is bound to pybind11's function record, which names no class)
    owner = getattr(thing, "__self__", None)
    cls = owner if inspect.isclass(owner) else type(owner)
    if owner is not None and not inspect.ismodule(owner) and cls.__module__.split(".")[0] == "cora":
        return cls.__name__ + "." + thing.__name__
    return _member_name(thing) or getattr(thing, "__name__", type(thing).__name__)


def _member_name(thing):
    """"Class.name" of a function that is a member of a class of the package, None for none (a
    method of a compiled class, taken from the class, knows no class of its own)."""
    for name, module in list(sys.modules.items()):
        if name != "cora" and not name.startswith("cora."):
            continue
        for cls in list(vars(module).values()):
            if inspect.isclass(cls):
                for member, value in vars(cls).items():
                    if value is thing:
                        return cls.__name__ + "." + member
    return None

# ----------------------------------------  END OF CODE  ----------------------------------------- #
