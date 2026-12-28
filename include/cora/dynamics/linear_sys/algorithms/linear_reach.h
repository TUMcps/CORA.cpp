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
// Last update:   14-December-2026
// Reviewed:      ---

// CORA.cpp only: the algorithms of an operation, as a variant

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/algorithms/adaptive.h"
#include "cora/dynamics/linear_sys/algorithms/decomposition.h"
#include "cora/dynamics/linear_sys/algorithms/from_start.h"
#include "cora/dynamics/linear_sys/algorithms/inner.h"
#include "cora/dynamics/linear_sys/algorithms/standard.h"
#include "cora/dynamics/linear_sys/algorithms/wrapping_free.h"

#include <variant>

namespace cora::dynamics::alg {
/// The algorithms of LinearSys::reach; the first is the default.
using LinearReach = std::variant<Standard, WrappingFree, FromStart, Decomposition>;

/// The algorithms of LinearSys::reach for a zonotope as the initial set: those of LinearReach,
/// which have steps, Inner, which computes the sets at the step times only, and Adaptive, which
/// tunes the steps.
using ZonotopeLinearReach =
    std::variant<Standard, WrappingFree, FromStart, Decomposition, Inner, Adaptive>;

/// The algorithms of LinearSys::reach on polynomial zonotopes, which keep the class of the set;
/// the first is the default.
using PolyLinearReach = std::variant<Standard, WrappingFree>;

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
