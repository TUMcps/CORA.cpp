// priv_merge_buckets - the merge buckets of an activation, a step of compute_reduced_network
//
// getMergeBuckets: the finite values of the activation at -inf and inf, where its output settles
// (a ReLU's 0; a sigmoid's 0 and 1); compute_reduced_network merges the neurons whose output range
// lies near one.
//
// See also: priv_merge_buckets.h, reduce_network.cpp
//
// References: none (methods of the toolbox, no paper's algorithm)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       23-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/nonlinear/@nnActivationLayer/getMergeBuckets.m
// CORA: nn/layers/nonlinear/nnReLULayer.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "nn/neural_network/private/priv_merge_buckets.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "nn/neural_network/private/priv_layers.h"

#include <cmath>
#include <limits>
#include <vector>

namespace cora::nn {


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS std::vector<double> priv_merge_buckets(Activation activation) {
    // 1. the activation at the two infinities (NaN, as sqrt(-inf) is for MATLAB's complex inf, too)
    const double inf = std::numeric_limits<double>::infinity();
    const Tensor limits = Tensor::from_data({-inf, inf}, {2});
    // 2. the buckets found
    std::vector<double> buckets;
    // 3. the finite values of the activation at the infinities
    for (const double v : priv_apply(activation, limits).data()) {
        if (std::isfinite(v)) {
            buckets.push_back(v);
        }
    }
    // 4. the buckets
    return buckets;
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
