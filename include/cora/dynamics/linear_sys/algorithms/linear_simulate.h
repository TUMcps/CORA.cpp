// linear_simulate - the algorithms of LinearSys::simulate
//
// The std::variant of the algorithms that LinearSys::simulate accepts, the first one is the default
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

#include "cora/dynamics/linear_sys/algorithms/exact.h"

#include <variant>

namespace cora::dynamics::alg {
/// The algorithms of LinearSys::simulate; the first is the default.
using LinearSimulate = std::variant<Exact>;

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
