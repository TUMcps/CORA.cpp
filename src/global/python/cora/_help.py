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
    page = cora.help_json(LinearSys.reach)       # the same page as data (a dict), for programs
    cora.proofs("proven", Zonotope, "outer")     # which operations are proven (a dict)

cora.help prints, cora.choices (_choices.py) returns. Both take a class, an instance, a function or
a bound method, or its name as a string ("LinearSys.reach", "cora.sets.Zonotope"); the texts are
written by the library (cora/global/help.h) with Python's calls. Neither is exported by `from cora
import *`.
"""

# Authors:       Claude Opus 5.5, Claude Sonnet 5.6
# Written:       09-December-2026
# Last update:   21-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import inspect
import json
import os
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


def help_json(name=None, argument=None, entry=None, language="python"):
    """Returns the page of cora.help as data: a dict of its kind, name, summary, syntax, inputs,
    outputs, guarantee, choices, examples, CORA counterpart and the call of help that shows it.

    Syntax:
        page = cora.help_json()
        page = cora.help_json(name)
        page = cora.help_json(name, argument)
        page = cora.help_json(name, argument, entry, language)

    Inputs:
        name - a class, instance, function or bound method, or its name as a string; optional,
               default the overview
        argument - an argument with choices or a group, as for cora.help; optional
        entry - one entry of that table; optional
        language - the language of the calls in the page:
          "python" (default)   Python's calls
          "cpp"                C++'s calls

    Outputs:
        page - the dict, the same as C++'s cora::help_json(...).dump() read by json.loads

    See also: cora.help, cora.choices
    """
    return json.loads(_cora._help_json(_name_of(name), argument or "", entry or "", language))


def proofs(status=None, cls=None, guarantee=None):
    """Returns the operations of cora.help by their proof status, with the CORALean theorems.

    Syntax:
        result = cora.proofs()
        result = cora.proofs(status)
        result = cora.proofs(status, cls, guarantee)

    Inputs:
        status - "proven", "conditional", "unproven" or "none", of the operation or of one of its
                 variants (an
                 algorithm, a value of method or type); optional, default any
        cls - a class or its name ("Zonotope"), only its methods; optional, default all
        guarantee - "outer", "exact" or "inner", the guarantee the docstring states; optional

    Outputs:
        result - the dict, the same as C++'s cora::proofs(...).dump() read by json.loads

    See also: cora.help_json
    """
    return json.loads(_cora._proofs_json(status or "", _name_of(cls), guarantee or ""))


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
                    # a static method stands in its class wrapped
                    if value is thing or getattr(value, "__func__", None) is thing:
                        return cls.__name__ + "." + member
    return None


def _description(function):
    """The first line of the docstring of the function; "" without one."""
    doc = inspect.getdoc(function) or ""
    return doc.split("\n\n")[0].replace("\n", " ")


def _source(function):
    """The file and line of the function, "my_file.py:12"."""
    code = getattr(function, "__code__", None)
    if code is None:
        return "Python"
    return os.path.basename(code.co_filename) + ":" + str(code.co_firstlineno)

# ----------------------------------------  END OF CODE  ----------------------------------------- #
