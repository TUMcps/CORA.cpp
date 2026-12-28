"""dynamics - the systems, hybrid automata, reachable sets, trajectories and conformance

The continuous systems (`LinearSys`, `NonlinearSys`, their discrete-time and ARX forms, ...), the
hybrid automata with their locations, transitions and resets, the neural network control system,
the problems and results of reachability analysis (`ReachProblem`, `ReachSet` and their variants,
`Trajectory`, `VerifyResult`, `VerifyLoop`) and the data and results of conformance checking and
identification.
The built-in algorithms are the classes of `alg`; one written in Python is registered with
`register_algorithm`, its options typed as in `options` (`Option`, `TimeStep`, ...). `mat_exp` is
the matrix exponential of the linear systems. `spaceex2cora` reads the models of SpaceEx,
`cora2spaceex` writes them. `load_power_system_case` and
`power_system2cora` build the system of a power grid, `conf_synth_gray` is grey-box conformance,
`falsify` searches a violating run of a black box.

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
    GeneratorParameters,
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
    Location,
    NeurNetContrSys,
    NonlinDASys,
    NonlinearARX,
    NonlinearReset,
    NonlinearStep,
    NonlinearSys,
    NonlinearSysDT,
    OneStep,
    ParallelHybridAutomaton,
    Partition,
    PowerSystemCase,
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
    conf_synth_gray,
    cora2spaceex,
    create_test_suite,
    falsify,
    krylov_subspace,
    load_power_system_case,
    mat_exp,
    power_system2cora,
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
    "power_system2cora",
    "load_power_system_case",
    "conf_synth_gray",
    "falsify",
    "PowerSystemCase",
    "GeneratorParameters",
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
    "LinearARX",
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
