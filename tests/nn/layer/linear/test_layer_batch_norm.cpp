// test_layer_batch_norm - the batch norm layer: (x - mean) / sqrt(var + eps) * scale + offset
//
// The folded map equals the three steps of CORA's inference mode per channel; an input that is no
// image is refused.

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/linear/nnBatchNormLayer.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/batch_norm.h"
#include "testing.h"

#include <cmath>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The layer's map of the rows x, with its bias.
Tensor aux_apply(const Layer &layer, const Tensor &x) { return layer.rows(x) + layer.b; }

void batch_norm(const std::string &b) {
    // two channels of two pixels: (x - mean) / sqrt(var + eps) * scale + offset per channel
    const double eps = 1e-5;
    // the folded map equals the three steps of CORA's inference mode
    const Layer bn = BatchNorm(Tensor({2.0, 1.0}), Tensor({0.5, -1.0}), Tensor({1.0, 0.0}),
                               Tensor({3.0, 1.0}), {2, 1, 2}, eps);
    const Tensor x({{1.0, 4.0, 2.0, -2.0}});
    const double f0 = 2.0 / std::sqrt(3.0 + eps), f1 = 1.0 / std::sqrt(1.0 + eps);
    const std::vector<double> want{(1.0 - 1.0) * f0 + 0.5, (4.0 - 1.0) * f0 + 0.5, 2.0 * f1 - 1.0,
                                   -2.0 * f1 - 1.0};
    check(test::close(aux_apply(bn, x), want, 1e-12), b + ": batch norm in inference mode");
    // statistics of 0 and 1 leave the input as it is
    const Layer one =
        BatchNorm(Tensor({1.0}), Tensor({0.0}), Tensor({0.0}), Tensor({1.0}), {1, 1, 2}, 0.0);
    check(test::close(aux_apply(one, Tensor({{5.0, -7.0}})), std::vector<double>{5.0, -7.0}),
          b + ": the identity statistics, one entry each");
    check(test::raises(
              [] { BatchNorm(Tensor({1.0}), Tensor({0.0}), Tensor({0.0}), Tensor({1.0}), {2, 2}); },
              Error::wrong_input_in_constructor),
          b + ": an input that is no image");
    {
        // a valid call without checks
        ChecksScope off(false);
        check(BatchNorm(Tensor({1.0}), Tensor({0.0}), Tensor({0.0}), Tensor({1.0}), {1, 1, 1})
                      .outputs() == 1,
              b + ": a valid call without checks");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { batch_norm(b); });
    return test::finish("BatchNorm layer");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
