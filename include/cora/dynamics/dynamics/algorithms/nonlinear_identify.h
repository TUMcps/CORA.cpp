// nonlinear_identify - the algorithms of the identification of a nonlinear system
//
// The std::variant of the algorithms that the identification of a nonlinear system accepts, the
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

#include "cora/dynamics/dynamics/algorithms/dmd.h"
#include "cora/dynamics/dynamics/algorithms/nested.h"
#include "cora/dynamics/dynamics/algorithms/simulation_fit.h"
#include "cora/dynamics/dynamics/algorithms/sparse.h"

#include <variant>

namespace cora::dynamics::alg {
/// The algorithms of the identification of a nonlinear system; the first is the default.
using NonlinearIdentify = std::variant<Dmd, SimulationFit, Sparse, Nested>;

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
