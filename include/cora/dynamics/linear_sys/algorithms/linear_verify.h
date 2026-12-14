// linear_verify - the algorithms of LinearSys::verify
//
// The std::variant of the algorithms that LinearSys::verify accepts, the first one is the default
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

#include "cora/dynamics/linear_sys/algorithms/reach_avoid_krylov.h"
#include "cora/dynamics/linear_sys/algorithms/reach_avoid_support_function.h"
#include "cora/dynamics/linear_sys/algorithms/reach_avoid_zonotope.h"

#include <variant>

namespace cora::dynamics::alg {
/// The algorithms of LinearSys::verify; the first is the default.
using LinearVerify = std::variant<ReachAvoidSupportFunction, ReachAvoidZonotope, ReachAvoidKrylov>;

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
