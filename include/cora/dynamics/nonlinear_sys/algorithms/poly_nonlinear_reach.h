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
// Last update:   14-December-2026
// Reviewed:      ---

// CORA.cpp only: the algorithms of an operation, as a variant

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/set_operations.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/algorithms/polynomialization.h"
#include "cora/dynamics/nonlinear_sys/algorithms/polynomialization_adaptive.h"

#include <variant>

namespace cora::dynamics::alg {
/// The algorithms of NonlinearSys::reach on polynomial zonotopes; the first is the default.
using PolyNonlinearReach = std::variant<Polynomialization, Linearization>;

/// The algorithms of NonlinearSys::reach on polynomial zonotopes that Python runs: those of
/// PolyNonlinearReach, which have a fixed step size and so run step by step, and the adaptive one.
using PolyNonlinearReachAll =
    std::variant<Polynomialization, PolynomializationAdaptive, Linearization>;

/// The operations the linearizing steps of NonlinearSys::reach apply to the set: the
/// linearization point, the box of the set, the map, the sum with the input and the error, and the
/// reduction; Python's reach refuses a class without them before it runs.
using NonlinearReachOperations =
    SetOperations<ops::HasCenter, ops::HasIntervalEnclosure, ops::HasLinearMap,
                  ops::HasPlusZonotope, ops::HasReduce>;

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
