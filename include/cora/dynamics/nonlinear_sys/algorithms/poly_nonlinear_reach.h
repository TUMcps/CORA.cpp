// poly_nonlinear_reach - the algorithms of NonlinearSys::reach on polynomial zonotopes
//
// The std::variant of the algorithms that NonlinearSys::reach on polynomial zonotopes accepts, the
// first one is the default of Python; a wrong combination of system and algorithm does not compile.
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

#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/algorithms/polynomialization.h"

#include <variant>

namespace cora::dynamics::alg {
/// The algorithms of NonlinearSys::reach on polynomial zonotopes; the first is the default.
using PolyNonlinearReach = std::variant<Polynomialization, Linearization>;

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
