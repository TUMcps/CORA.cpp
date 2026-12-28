// priv - the private functions of markov_chain: how the inputs change
//
// Syntax:
//           Tensor G = priv_input_change(m, gamma);
//
// Inputs:
//           m - the number of inputs
//           gamma - how freely the inputs change, positive
//
// Outputs:
//           G - column j: the probability of the inputs that follow the input j (m, m)
//
// See also: cora/dynamics/markov_chain/markov_chain.h

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_gammaMatrix.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/partition/partition.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>

namespace cora::dynamics {

/// The weights 1 / ((i - j)^2 + gamma), every column of the sum 1.
Tensor priv_input_change(int64_t m, double gamma);

/// Raises unless the segments of the first dimension have one width and `cell` is in the first.
void priv_check_road(const Partition &field, int64_t cell);


} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
