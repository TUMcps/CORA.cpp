// priv_verify_over_input - the outer solution of an input set over one step, for the second loop
//
// See also: priv_verify_over_input.cpp

// Authors:       Claude Opus 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_verifyRA_supportFunc.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <optional>
#include <vector>

namespace cora::dynamics {

/// Generators, as columns, of a zonotope about 0 that holds the solutions at time_step of
/// x' = A x + u, u in GU [-1, 1]^m, from 0; none if the series needs too many terms.
std::optional<Tensor> priv_verify_over_input(const Tensor &A, const Tensor &GU,
                                             const std::vector<double> &scales, double time_step);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
