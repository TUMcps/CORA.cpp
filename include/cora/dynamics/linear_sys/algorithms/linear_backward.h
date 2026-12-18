// linear_backward - the algorithms of LinearSys::reach_backward
//
// The std::variant of the algorithms that LinearSys::reach_backward accepts, the first one is the
// default of Python; a wrong combination of system and algorithm does not compile.
//
// See also: algorithms.h
//
// References: none (a variant of the algorithms, not a method)

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the algorithms of an operation, as a variant

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/algorithm.h"
#include "cora/dynamics/linear_sys/algorithms/backward_ae.h"
#include "cora/dynamics/linear_sys/algorithms/backward_ea.h"

#include "cora/sets/set.h"

#include <variant>

namespace cora::dynamics {
class LinearSys;
}

namespace cora::dynamics::alg {
/// The algorithms of LinearSys::reach_backward; the first is the default.
using LinearBackward = std::variant<BackwardAe, BackwardEa>;

/// An algorithm of LinearSys::reach_backward: one of LinearBackward, or one of one's own.
using BackwardOf = AlgorithmOf<ReachSet<sets::Set>, LinearSys, BackwardProblem>;

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
