// error_bound - how the error of a linearization step is bounded: region or loop
//
// The error of a Linearization step at tensor_order 2: region checks one region of the step once
// and fails if the time step is too large; loop guesses the error and enlarges it until it holds
// (tensor order 3 always uses it).
//
// See also: linearization.h
//
// References: none (an option of the algorithms, not a method)

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA.cpp only: the choices of the options of reach, as CORA's strings

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

namespace cora::dynamics::alg {
/// The error of a Linearization step at tensor_order 2: region (checks one region of the step once;
/// fails if the time step is too large), or loop (guesses the error and enlarges it until it holds;
/// tensor order 3 and, with a linear step other than cora, polynomial zonotopes always use it).
enum class ErrorBound {
    /// The error bound over the region of the step.
    region,
    /// The error bound by the loop over the steps.
    loop,
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
