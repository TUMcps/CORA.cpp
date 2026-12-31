"""_register - cora.register: an own method for any operation that chooses one by name

    @cora.register(Zonotope.reduce, "my_box", guarantee="outer")
    def my_box(Z, order): return Z.interval().zonotope()
    Z.reduce("my_box", 2)

    @cora.register(LinearSys.reach, "my_euler")                       # an algorithm of a system
    @cora.register(NeuralNetwork.verify, "corners", argument="falsification_method")
    @cora.register(cora.backend, "jax")                               # a class: a backend

See also: cora.choices, cora.help("register")
"""

# Authors:       Claude Opus 5.6
# Written:       30-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA.cpp only: CORA has no own methods by name.

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import inspect

from . import _cora
from ._help import _description, _name_of, _source


def register(operation, name, argument=None, guarantee="", replace=False, **options):
    """A decorator that registers an own method under a name, for any operation that chooses one.

    The operation then takes the name like a built-in one, and cora.choices and cora.help list it.
    A built-in name is never replaced. CORA checks the type and the size of what the method
    returns, not that it is right: a result made with it never counts as proven.

    Syntax:
        @cora.register(operation, name)
        @cora.register(operation, name, argument, guarantee, replace, **options)

    Inputs:
        operation - what it is for: Zonotope.reduce, LinearSys.reach, NeuralNetwork.verify, ...
        name - the name it is chosen by
        argument - the argument it is chosen by, "falsification_method"; optional if the operation
            has one such argument
        guarantee - what you promise of the result: "outer", "inner" or "exact"; optional, only
            shown in help and choices
        replace - whether an own method of the name is replaced, for notebooks; optional, default:
            False
        options - what the kind of method takes besides, see cora.help("register")

    Outputs:
        the function, or for an algorithm the algorithm

    Example:
        @cora.register(Zonotope.reduce, "my_box", guarantee="outer")
        def my_box(Z, order): return Z.interval().zonotope()

    See also: cora.choices, cora.help("register")
    """
    return _decorator(_name_of(operation), name, argument, guarantee, replace, options)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #


def _decorator(operation, name, argument, guarantee, replace, options):
    """The decorator of the kind of method that the operation takes."""
    # the kinds with a module of their own, read when they are needed
    if operation == "backend":
        from ._python_backend import register_backend
        return register_backend(name, replace=replace)
    if operation == "NeuralNetwork.verify":
        from .nn.strategies import register_strategy
        return register_strategy(name, argument, replace, **options)
    # a table of methods
    key = f"{operation}:{argument or 'method'}"
    if key in _cora._method_tables():
        return _of_table(key, name, guarantee, replace)
    # an algorithm of a system; it refuses an operation that takes none
    from .dynamics.extend import register_algorithm
    return register_algorithm(operation, name, replace=replace)


def _of_table(key, name, guarantee, replace):
    """The decorator that stores a function in a table of methods."""
    def store(function):
        _cora._register_method(key, name, function, _count(function), _description(function),
                               _source(function), guarantee, replace)
        return function
    return store


def _count(function):
    """How many arguments the function takes by position; all of them for *args."""
    try:
        parameters = inspect.signature(function).parameters.values()
    except (TypeError, ValueError):  # a compiled function that does not say
        return 1000
    if any(p.kind is p.VAR_POSITIONAL for p in parameters):
        return 1000
    return sum(p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.default is p.empty
               for p in parameters)

# ----------------------------------------  END OF CODE  ----------------------------------------- #
