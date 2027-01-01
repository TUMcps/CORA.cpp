// dae_reach - the algorithms of NonlinDASys::reach
//
// The std::variant of the algorithms that NonlinDASys::reach accepts, the first one is the default
// of Python; a wrong combination of system and algorithm does not compile.
//
// See also: algorithms.h
//
// References: none (a variant of the algorithms, not a method)

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA.cpp only: the algorithms of an operation, as a variant

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/algorithm.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlin_das_sys/algorithms/dae_linearization.h"
#include "cora/dynamics/nonlin_das_sys/algorithms/dae_linearization_adaptive.h"
#include "cora/dynamics/nonlin_das_sys/algorithms/dae_linearization_split.h"

#include <variant>

namespace cora::dynamics {
class NonlinDASys;
struct DaeDecomposition;
} // namespace cora::dynamics

namespace cora::dynamics::alg {
/// The algorithms of NonlinDASys::reach by name; the first is the default.
using DaeReach = std::variant<DaeLinearization, DaeLinearizationAdaptive, DaeLinearizationSplit>;

/// An algorithm of NonlinDASys::reach: the system, the problem and the decomposition (or none).
using DaeReachOf =
    Algorithm<ReachSet<>(const NonlinDASys &, const ReachProblem<> &, const DaeDecomposition *)>;

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
