"""strategies - own attacks, boundings and heuristics of the network verifier

Each decorator gives a function a name, which the options of verify then take:

    @cora.nn.register_attack("corners")
    def corners(task):
        return np.concatenate([task.lo, task.hi])

    options = cora.nn.NnVerifyOptions(falsification_method="corners")
    result = cora.nn.verify_instance("net.onnx", "prop.vnnlib", 60, options)

A task holds the network (task.net), the input intervals (task.lo, task.hi), the unsafe polytopes
task.A[p] y <= task.b[p] of the intervals task.poly_case[p], and task.seconds, the time left.

verify checks every point of an attack, so a wrong attack finds nothing. The "unsat" of a bounding
is not checked: result.trusted then names the bounding, and no guarantee of the library holds.
A name registered again is replaced, a name of the library is refused.

See also: cora.nn.verify_strategies, cora.nn.NnVerifyOptions, docs/nn_verification.md
"""

# Authors:       Claude Opus 5.6
# Written:       30-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

from .. import _cora


def register_attack(name):
    """A decorator: f(task) returns points that may be counterexamples, one per row, or None; the
    option is falsification_method."""
    return _register(_cora._register_attack, name)


def register_bounding(name):
    """A decorator: f(task) returns "unsat" (no input reaches an unsafe polytope) or "unknown"; the
    option is bounding_method. Nothing checks its "unsat": result.trusted names it."""
    return _register(_cora._register_bounding, name)


def register_heuristic(name, sens=False, grad=False):
    """A decorator: f(l, u, er, sens, grad) returns the score of every neuron (B, n) from its
    bounds, approximation errors, sensitivities and gradients, the last two only if asked for here
    (else None); the option is neuron_split_heuristic."""
    return _register(_cora._register_heuristic, name, sens, grad)


def register_input_split_heuristic(name):
    """A decorator: f(lo, hi) returns the dimension to split of every interval (B, n); the option is
    input_split_heuristic, for the bounding "zonotope"."""
    return _register(_cora._register_input_split_heuristic, name)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #


def _register(store, name, *more):
    """The decorator that stores the function under the name."""
    def register(function):
        store(name, function, *more)
        return function
    return register

# ----------------------------------------  END OF CODE  ----------------------------------------- #
