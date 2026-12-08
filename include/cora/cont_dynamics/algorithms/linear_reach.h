// linear_reach - the algorithms of LinearSys::reach
//
// The std::variant of the algorithms that LinearSys::reach accepts, the first one is the default of
// Python; a wrong combination of system and algorithm does not compile.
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

#include "cora/cont_dynamics/algorithms/decomposition.h"
#include "cora/cont_dynamics/algorithms/from_start.h"
#include "cora/cont_dynamics/algorithms/standard.h"
#include "cora/cont_dynamics/algorithms/wrapping_free.h"

#include <variant>

namespace cora::dynamics::alg {
/// The algorithms of LinearSys::reach; the first is the default.
using LinearReach = std::variant<Standard, WrappingFree, FromStart, Decomposition>;

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
