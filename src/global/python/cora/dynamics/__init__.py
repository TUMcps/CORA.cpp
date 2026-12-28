"""dynamics - the systems, hybrid automata, reachable sets, trajectories and conformance

The continuous systems (`LinearSys`, `NonlinearSys`, their discrete-time and ARX forms, ...), the
hybrid automata with their locations, transitions and resets, the neural network control system,
the problems and results of reachability analysis (`ReachProblem`, `ReachSet` and their variants,
`Trajectory`, `VerifyResult`, `VerifyLoop`) and the data and results of conformance checking and
identification.
The built-in algorithms are the classes of `alg`; one written in Python is registered with
`register_algorithm`, its options typed as in `options` (`Option`, `TimeStep`, ...). `mat_exp` is
the matrix exponential of the linear systems. `spaceex2cora` reads the models of SpaceEx,
`cora2spaceex` writes them.

    from cora.dynamics import LinearSys, ReachProblem, alg
    from cora.sets import Zonotope

    problem = ReachProblem(initial_set=Zonotope(c, G), t_final=2.0)
    R = LinearSys(A).reach(problem, alg.Standard(time_step=0.1))

See also: cora.sets, cora.specification, cora.plotting
"""

# Authors:       Claude Sonnet 5.5, Claude Opus 5.5
# Written:       07-December-2026
# Last update:   14-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

from .._cora import (
    AffineSolution,
    CanonicalForm,
    CellShares,
    ConformCheck,
    ConformResult,
    ConstantSolution,
    ContDynamics,
    DataPoints,
    DiscDynamics,
    Dynamics,
    Falsification,
    FalsifyResult,
    FalsifyRun,
    GeneralOutputModel,
    HomogeneousSolution,
    HybridAutomaton,
    HybridReachSet,
    InputBind,
    IntersectingCells,
    LinearARX,
    Linearized,
    LinearReset,
    LinearSys,
    LinearSysDT,
    LinParamSys,
    LinProbSys,
    Location,
    MarkovChain,
    NeurNetContrSys,
    NonlinDASys,
    NonlinearARX,
    NonlinearReset,
    NonlinearStep,
    NonlinearSys,
    NonlinearSysDT,
    NonlinParamSys,
    OneStep,
    ParallelHybridAutomaton,
    Partition,
    ReachProblem,
    ReachProblemPolytope,
    ReachProblemPolyZonotope,
    ReachSet,
    ReachSetPolyZonotope,
    ReachSetSet,
    ReachState,
    ReachStep,
    SpaceExComponent,
    SpaceExModel,
    Trajectory,
    TrajectoryError,
    Transition,
    VerifyLoop,
    VerifyResult,
    cora2spaceex,
    create_test_suite,
    krylov_subspace,
    mat_exp,
    spaceex2cora,
)
from .._home import adopt
from . import alg
from .extend import Algorithm, Step, register_algorithm
from .options import (
    ErrorOrder,
    IntermediateOrder,
    KrylovError,
    MaxIterations,
    Option,
    TaylorTerms,
    TensorOrder,
    TimeStep,
    ZonotopeOrder,
)


__all__ = [
    "AffineSolution",
    "Algorithm",
    "ErrorOrder",
    "IntermediateOrder",
    "KrylovError",
    "MaxIterations",
    "Option",
    "TaylorTerms",
    "TensorOrder",
    "TimeStep",
    "ZonotopeOrder",
    "alg",
    "CanonicalForm",
    "CellShares",
    "ConformCheck",
    "ConformResult",
    "ConstantSolution",
    "ContDynamics",
    "DataPoints",
    "DiscDynamics",
    "Dynamics",
    "Falsification",
    "FalsifyResult",
    "FalsifyRun",
    "GeneralOutputModel",
    "HomogeneousSolution",
    "HybridAutomaton",
    "HybridReachSet",
    "InputBind",
    "IntersectingCells",
    "LinParamSys",
    "LinProbSys",
    "NonlinParamSys",
    "LinearARX",
    "MarkovChain",
    "LinearReset",
    "LinearSys",
    "LinearSysDT",
    "Linearized",
    "Location",
    "NeurNetContrSys",
    "NonlinDASys",
    "NonlinearARX",
    "NonlinearReset",
    "NonlinearStep",
    "NonlinearSys",
    "NonlinearSysDT",
    "OneStep",
    "ParallelHybridAutomaton",
    "Partition",
    "ReachProblem",
    "ReachProblemPolyZonotope",
    "ReachProblemPolytope",
    "ReachSet",
    "ReachSetPolyZonotope",
    "ReachSetSet",
    "ReachState",
    "ReachStep",
    "SpaceExComponent",
    "SpaceExModel",
    "Step",
    "Trajectory",
    "TrajectoryError",
    "Transition",
    "VerifyLoop",
    "VerifyResult",
    "cora2spaceex",
    "create_test_suite",
    "krylov_subspace",
    "mat_exp",
    "register_algorithm",
    "spaceex2cora",
]

adopt(__name__)

# ----------------------------------------  END OF CODE  ----------------------------------------- #
