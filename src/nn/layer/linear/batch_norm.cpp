// batch_norm - a batch normalization layer of a neural network, in inference mode
//
//           y = (x - mean) / sqrt(var + epsilon) .* scale + offset  (per channel)
//
// A linear layer of a network's list (layer.h): a set passes through it exactly. Followed by an
// activation, the two are one pair of the network; followed by another linear layer, the identity
// stands between them. The input is (channels, height, width); scale, offset, mean and variance are
// one entry or one per channel, folded into one elementwise affine map. Raises
// Error::wrong_input_in_constructor if the input is not (channels, height, width), epsilon is
// negative, or a parameter has neither one entry nor one per channel.
//
// Syntax:
//           L = BatchNorm(scale, offset, mean, var, input);
//           L = BatchNorm(scale, offset, mean, var, input, epsilon);
//
// Inputs:
//           scale - factors, one entry or one per channel (c)
//           offset - offsets, one entry or one per channel (c)
//           mean - the means, one entry or one per channel (c)
//           var - the variances, one entry or one per channel (c)
//           input - the shape (channels, height, width) of the input in C order
//           epsilon - the offset of the variance; optional, default: numerics::kBatchNormEpsilon
//
// Outputs:
//           L - the layer, an entry of a network's list
//
// See also: layer.h, cora/nn/neural_network/neural_network.h

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/linear/nnBatchNormLayer.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/layer/linear/batch_norm.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/elementwise_affine.h"
#include "global/format.h"
#include "nn/layer/private/priv_per_channel.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of BatchNorm are wrong.
void aux_check_inputs(const Tensor &scale, const Tensor &offset, const Tensor &mean,
                      const Tensor &var, const std::vector<int64_t> &input, double epsilon) {
    if (!(input.size() == 3 && epsilon >= 0)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "the input is (channels, height, width), got " + shape_text(input));
    }
    const int64_t C = input[0];
    if (!(priv_fits(scale, C) && priv_fits(offset, C) && priv_fits(mean, C) && priv_fits(var, C))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "scale, offset, mean and variance need one entry or " + std::to_string(C) +
                      " entries (one per channel)");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

BatchNorm::BatchNorm(const Tensor &scale, const Tensor &offset, const Tensor &mean,
                     const Tensor &var, const std::vector<int64_t> &input, double epsilon) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(scale, offset, mean, var, input, epsilon);
    }

    // 1. the dimensions of the input
    const int64_t C = input[0], pixels = input[1] * input[2];

    // 2. the folded map per channel: factor = scale / sqrt(var + epsilon)
    const Tensor spread = (priv_expand(var, C, 1) + epsilon).sqrt();
    // 3. the factor per channel
    const Tensor factor = priv_expand(scale, C, 1).divide(spread);
    // 4. the shift per channel
    const Tensor shift = priv_expand(mean, C, 1).multiply(factor);
    // 5. the bias per channel
    const Tensor bias = priv_expand(offset, C, 1).subtract(shift);
    // 6. each channel's values over its pixels, as a gather with the factors
    static_cast<Layer &>(*this) =
        ElementwiseAffine(priv_expand(factor, C, pixels), priv_expand(bias, C, pixels), C * pixels);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
