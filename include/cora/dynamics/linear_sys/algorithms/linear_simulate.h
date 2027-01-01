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

#include "cora/dynamics/dynamics/algorithms/random_falsify.h"
#include "cora/dynamics/dynamics/algorithms/random_gaussian.h"
#include "cora/dynamics/dynamics/algorithms/random_rrt.h"
#include "cora/dynamics/dynamics/algorithms/random_standard.h"
#include "cora/dynamics/linear_sys/algorithms/exact.h"

#include <variant>

namespace cora::dynamics::alg {
/// The algorithms of LinearSys::simulate; the first is the default.
using LinearSimulate = std::variant<Exact>;

/// The algorithms of LinearSys::simulate_random: exact from uniform draws (the default), then the
/// samplings standard, gaussian, rrt and falsify.
using LinearSimulateRandom =
    std::variant<Exact, RandomStandard, RandomGaussian, RandomRrt, RandomFalsify>;

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
