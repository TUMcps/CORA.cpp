"""dynamics - the systems, hybrid automata, reachable sets, trajectories and conformance

The continuous systems (`LinearSys`, `NonlinearSys`, their discrete-time and ARX forms, ...), the
hybrid automata with their locations, transitions and resets, the neural network control system,
the problems and results of reachability analysis (`ReachProblem`, `ReachSet` and its variants,
`Trajectory`, `VerifyResult`) and the data and results of conformance checking and identification.
An algorithm written in Python is registered with `register_algorithm` and then run by the system
by name. `mat_exp` is the matrix exponential of the linear systems.

    from cora import Tensor
    from cora.dynamics import LinearSys
    from cora.sets import Zonotope

    R = LinearSys(A).reach(initial_set=Zonotope(c, G), t_final=2.0, alg="standard", time_step=0.1)

See also: cora.sets, cora.specification, cora.plotting
"""

# Authors:       Claude Sonnet 5.5
# Written:       07-December-2026
# Last update:   08-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

from .._cora import (
    AffineSolution,
    CanonicalForm,
    ConformCheck,
    ConformResult,
    ConstantSolution,
    DataPoints,
    Falsification,
    GeneralOutputModel,
    HomogeneousSolution,
    HybridAutomaton,
    HybridReachSet,
    LinearARX,
    Linearized,
    LinearReset,
    LinearSys,
    LinearSysDT,
    LinParamSys,
    Location,
    NeurNetContrSys,
    NonlinDASys,
    NonlinearARX,
    NonlinearStep,
    NonlinearSys,
    NonlinearSysDT,
    OneStep,
    ReachProblem,
    ReachSet,
    ReachSetPolyZonotope,
    ReachSetSet,
    ReachState,
    ReachStep,
    Trajectory,
    TrajectoryError,
    Transition,
    VerifyResult,
    mat_exp,
)
from .._home import adopt
from .extend import register_algorithm


__all__ = [
    "AffineSolution",
    "CanonicalForm",
    "ConformCheck",
    "ConformResult",
    "ConstantSolution",
    "DataPoints",
    "Falsification",
    "GeneralOutputModel",
    "HomogeneousSolution",
    "HybridAutomaton",
    "HybridReachSet",
    "LinParamSys",
    "LinearARX",
    "LinearReset",
    "LinearSys",
    "LinearSysDT",
    "Linearized",
    "Location",
    "NeurNetContrSys",
    "NonlinDASys",
    "NonlinearARX",
    "NonlinearStep",
    "NonlinearSys",
    "NonlinearSysDT",
    "OneStep",
    "ReachProblem",
    "ReachSet",
    "ReachSetPolyZonotope",
    "ReachSetSet",
    "ReachState",
    "ReachStep",
    "Trajectory",
    "TrajectoryError",
    "Transition",
    "VerifyResult",
    "mat_exp",
    "register_algorithm",
]

adopt(__name__)

# ----------------------------------------  END OF CODE  ----------------------------------------- #
