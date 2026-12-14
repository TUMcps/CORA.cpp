// priv_merge_buckets - the merge buckets of an activation, a step of compute_reduced_network
//
// The finite values of the activation at -inf and inf, where its output settles (a ReLU's 0; a
// sigmoid's 0 and 1).
//
// Syntax:
//           buckets = priv_merge_buckets(activation);
//
// Inputs:
//           activation - the activation of a pair
//
// Outputs:
//           buckets - the finite values of the activation at -inf and inf
//
// See also: priv_merge_buckets.cpp, reduce_network.cpp

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/nonlinear/@nnActivationLayer/getMergeBuckets.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/layer/layer.h"

#include <vector>

namespace cora::nn {

/// The finite values of the activation at -inf and inf (a ReLU's 0; a sigmoid's 0 and 1).
std::vector<double> priv_merge_buckets(Activation activation);

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
