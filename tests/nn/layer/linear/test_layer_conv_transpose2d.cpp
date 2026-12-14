// test_layer_conv_transpose2d - the transposed convolution: the convolution it inverts, transposed
//
// A 2 x 2 kernel of ones on a 2 x 2 input of ones overlaps in the middle of the 3 x 3 output; its
// matrix is the transpose of the convolution's; a kernel that does not fit is refused.

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/linear/nnConvTranspose2DLayer.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/conv2d.h"
#include "cora/nn/layer/linear/conv_transpose2d.h"
#include "cora/nn/neural_network/neural_network.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void the_transpose(const std::string &b) {
    const Layer up = ConvTranspose2d(Tensor::ones({1, 1, 2, 2}), Tensor::zeros({9}), {1, 3, 3});
    check(up.inputs() == 4 && up.outputs() == 9, b + ": four inputs, nine outputs");
    check(test::close(NeuralNetwork({up}).evaluate(Tensor({{1.0, 1.0, 1.0, 1.0}})),
                      {1.0, 2.0, 1.0, 2.0, 4.0, 2.0, 1.0, 2.0, 1.0}, 0.0),
          b + ": the windows overlap in the middle");
    const Layer down = Conv2d(Tensor::ones({1, 1, 2, 2}), Tensor::zeros({4}), {1, 3, 3});
    check(test::close(up.dense(), down.dense().matrix_transpose(), 0.0),
          b + ": the transpose of the convolution's matrix");
}

void wrong_inputs_are_refused(const std::string &b) {
    check(test::raises(
              [] { ConvTranspose2d(Tensor::ones({1, 1, 2, 2}), Tensor::zeros({8}), {1, 3, 3}); },
              Error::wrong_input_in_constructor),
          b + ": a bias of the wrong length");
    {
        // a valid call without checks
        ChecksScope off(false);
        check(
            ConvTranspose2d(Tensor::ones({1, 1, 1, 1}), Tensor::zeros({1}), {1, 1, 1}).outputs() ==
                1,
            b + ": a valid call without checks");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_transpose(b);
        wrong_inputs_are_refused(b);
    });
    return test::finish("ConvTranspose2d layer");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
