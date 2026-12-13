// generator_reduction - the generators of a batch of zonotopes reduced to a fixed number
//
// A batch of zonotopes (B, q, n) with more than max_gens generators is reduced to exactly max_gens:
// the generators are sorted by their L1 length (ascending, stable), the first max_gens - n stay as
// they are, and the others are replaced by the box that contains them, one axis-parallel
// generator per dimension of the radius sum |g| of the replaced ones. The enclosure is sound
// (the box contains the sum of the replaced generators' segments). The shortest generators are
// kept and the longest boxed, the opposite of Girard's reduction. A batch whose generators fit (q
// <= max_gens - n) is returned unchanged (docs/cora-differences.md). The center and the radius dr
// of the interval center are untouched. Raises Error::dimension_mismatch unless the centers are (B,
// n) and the generators (B, q, n), and Error::wrong_value if max_gens is below n.
//
// Syntax:
//           generator_reduction() - the reduction, e.g.
//           R = NeuralNetwork::reduce_generators(Z, max_gens);
//
// Inputs:
//           Z - the batch: centers c (B, n), generators G (B, q, n), radius dr (B, n) or undefined
//           max_gens - the number of generators of the result, at least n
//
// Outputs:
//           R - the reduced batch with max_gens generators
//
// See also: cora/nn/neural_network/neural_network.h, evaluate_batch.cpp
//
// References: none (a layer of the toolbox, no paper's algorithm)

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/linear/nnGeneratorReductionLayer.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/zonotope_batch_options.h"
#include "global/format.h"

#include <cstdint>
#include <string>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NeuralNetwork::reduce_generators are wrong.
void aux_check_inputs(const ZonotopeBatch &Z, int64_t max_gens) {
    if (!(Z.c.ndim() == 2 && Z.G.ndim() == 3 && Z.G.shape()[0] == Z.c.shape()[0] &&
          Z.G.shape()[2] == Z.c.shape()[1])) {
        CORA_FAIL(Error::dimension_mismatch, "the centers are (B, n) and the generators (B, q, "
                                             "n), got " +
                                                 shape_text(Z.c.shape()) + " and " +
                                                 shape_text(Z.G.shape()));
    }
    const int64_t n = Z.c.shape()[1];
    if (!(max_gens >= n)) {
        CORA_FAIL(Error::wrong_value, "max_gens must be at least the dimension " +
                                          std::to_string(n) + ", got " + std::to_string(max_gens));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ZonotopeBatch NeuralNetwork::reduce_generators(const ZonotopeBatch &Z, int64_t max_gens) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(Z, max_gens);
    }

    // 1. the number of dimensions and generators
    const int64_t n = Z.c.shape()[1], q = Z.G.shape()[1];

    // 2. the number of generators to keep
    const int64_t keep = max_gens - n;
    // 3. nothing to reduce
    if (q <= keep) {
        return Z;
    }
    // 4. the generators by ascending length: the first `keep` stay, the rest become a box
    const Tensor order = Z.G.abs().sum(-1).argsort(1);
    // 5. the generators in that order
    const Tensor rows = order.expand_dims(-1).broadcast_to({Z.G.shape()[0], q, n});
    // 6. the sorted generators
    const Tensor sorted = Z.G.take_along_axis(rows, 1);
    // 7. the box of the rest
    const Tensor box = sorted.slice(1, keep, q).abs().sum(1);
    // 8. the box as diagonal generators
    const Tensor diagonal = box.expand_dims(-1).multiply(box.eye_like(n).expand_dims(0));
    // 9. the reduced batch
    return {Z.c, Tensor::concat({sorted.slice(1, 0, keep), diagonal}, 1), Z.dr};
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
