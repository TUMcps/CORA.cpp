"""strategies - own attacks, boundings and heuristics of the network verifier

cora.register gives a function a name, which the options of verify then take:

    @cora.register(cora.nn.NeuralNetwork.verify, "corners", "falsification_method")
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


def register_strategy(name, argument, replace=False, **options):
    """The decorator of cora.register(NeuralNetwork.verify, name, argument)."""
    if argument not in STORES:
        raise ValueError(f"NeuralNetwork.verify takes own methods for {', '.join(STORES)}; say "
                         f"which one, argument={next(iter(STORES))!r}, got {argument!r}")
    def store(function):
        STORES[argument](name, function, **options)
        return function
    return store


# how each argument of NnVerifyOptions stores an own method
STORES = {
    # f(task) returns points that may be counterexamples, one per row, or None
    "falsification_method": _cora._register_attack,
    # f(task) returns "unsat" (no input reaches an unsafe polytope) or "unknown"; nothing checks
    # its "unsat": result.trusted names it
    "bounding_method": _cora._register_bounding,
    # f(l, u, er, sens, grad) returns the score of every neuron (B, n) from its bounds and
    # approximation errors; the last two only with sens=True and grad=True, else None
    "neuron_split_heuristic": lambda name, f, sens=False, grad=False:
        _cora._register_heuristic(name, f, sens, grad),
    # f(lo, hi) returns the dimension to split of every interval (B, n), for "zonotope"
    "input_split_heuristic": _cora._register_input_split_heuristic,
}

# ----------------------------------------  END OF CODE  ----------------------------------------- #
