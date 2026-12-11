// linear_step - the linear step of a linearization: closed_form, cora or coralean
//
// The one-step solution of the linearized, affine system that Linearization and
// LinearizationAdaptive use: closed_form (default) in closed form, cora by the matrix exponential
// and the inverse of A, coralean by the verified float implementation (slower).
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
/// The linear step of a linearization: closed_form (default), the one-step solution of the affine
/// system in closed form; cora, the one-step solution by the matrix exponential and the inverse of
/// A; coralean, the step of the verified float implementation (slower).
enum class LinearStep {
    /// The step by the matrix exponential and the inverse of A.
    cora,
    /// The closed form of the linear step.
    closed_form,
    /// The step of the verified float implementation.
    coralean,
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
