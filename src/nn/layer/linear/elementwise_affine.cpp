// elementwise_affine - an elementwise affine layer of a neural network
//
//           y = scale .* x + offset
//
// A linear layer of a network's list (layer.h): a set passes through it exactly. Followed by an
// activation, the two are one pair of the network; followed by another linear layer, the identity
// stands between them. The scale and the offset are one entry (all values) or one per value; the
// layer is a gather with factors. Raises Error::wrong_input_in_constructor if the scale or the
// offset has neither one entry nor n.
//
// Syntax:
//           L = ElementwiseAffine(scale, offset, n);
//
// Inputs:
//           scale - factors, one entry or one per value (n)
//           offset - offsets, one entry or one per value (n)
//           n - the number of values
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
// CORA: nn/layers/linear/nnElementwiseAffineLayer.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/layer/linear/elementwise_affine.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/gather.h"
#include "global/format.h"
#include "nn/layer/private/priv_per_channel.h"

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ElementwiseAffine are wrong.
void aux_check_inputs(const Tensor &scale, int64_t n, const Tensor &offset) {
    // CORA: scale and offset are scalars or vectors of the size of the input
    if (!(priv_fits(scale, n) && priv_fits(offset, n))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "scale and offset need one entry or " + std::to_string(n) + " entries, got " +
                      shape_text(scale.shape()) + " and " + shape_text(offset.shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ElementwiseAffine::ElementwiseAffine(const Tensor &scale, const Tensor &offset, int64_t n) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(scale, n, offset);
    }

    // 1. a gather of every input to its own output with the factors
    std::vector<int64_t> index(static_cast<std::size_t>(n));
    // 2. the identity of the indices
    std::iota(index.begin(), index.end(), int64_t(0));
    // 3. the gather with the factors
    static_cast<Layer &>(*this) =
        Gather(index, n, priv_expand(offset, n, 1), priv_expand(scale, n, 1));
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
