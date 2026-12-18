// linear_isconform - the algorithms of LinearSysDT::isconform
//
// The std::variant of the algorithms that LinearSysDT::isconform accepts, the first one is the
// default of Python; a wrong combination of system and algorithm does not compile.
//
// See also: algorithms.h
//
// References: none (a variant of the algorithms, not a method)

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the algorithms of an operation, as a variant

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys_dt/algorithms/isconform_brute_force.h"
#include "cora/dynamics/linear_sys_dt/algorithms/isconform_dyn.h"

#include <variant>

namespace cora::dynamics::alg {
/// The algorithms of LinearSysDT::isconform; the first is the default.
using LinearIsconform = std::variant<IsconformDyn, IsconformBruteForce>;

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
