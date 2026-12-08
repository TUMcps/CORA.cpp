// test_neural_network_conv2d_errors - a convolution, a gather and their windows refuse wrong inputs

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the convolution and gather layers are CORA.cpp's.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "testing.h"

#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Layer = NeuralNetwork::Layer;

/// The kernel, the bias and the shapes of a convolution that fits its input.
void convolution_inputs() {
    const NeuralNetwork::Conv2d spec;
    const Tensor kernel = Tensor::ones({2, 1, 2, 2});
    // the kernel against the channels of the input
    check(raises([&] { (void)Layer::conv2d(kernel, Tensor::zeros({18}), {2, 4, 4}, spec); },
                 Error::wrong_input_in_constructor),
          "conv2d: the kernel does not fit the channels");
    // a kernel larger than the input leaves no output pixel
    check(raises(
              [&] {
                  (void)Layer::conv2d(Tensor::ones({1, 1, 5, 5}), Tensor::zeros({1}), {1, 4, 4},
                                      spec);
              },
              Error::wrong_input_in_constructor),
          "conv2d: a kernel larger than the input has no output pixel");
    // the bias has one entry per output
    check(raises([&] { (void)Layer::conv2d(kernel, Tensor::zeros({3}), {1, 4, 4}, spec); },
                 Error::wrong_input_in_constructor),
          "conv2d: a bias of the wrong size");
    check(raises(
              [&] {
                  (void)Layer::conv_transpose2d(Tensor::ones({1, 2, 2, 2}), Tensor::zeros({3}),
                                                {2, 4, 4}, spec);
              },
              Error::wrong_input_in_constructor),
          "conv_transpose2d: a bias of the wrong size");
}

/// The reads of a layer that is no convolution, and the windows of one.
void windows_of_a_convolution() {
    const Layer dense{Tensor::eye(3), Tensor::zeros({3})};
    check(raises([&] { (void)dense.conv_reads({0}); }, Error::wrong_value),
          "conv_reads: a dense layer is no convolution");
    check(raises([&] { (void)Layer::conv_windows(dense, {0, 1}, 2, {0, 1}, 2); },
                 Error::wrong_input_in_constructor),
          "conv_windows: a dense layer is no convolution");
    const Layer conv = Layer::conv2d(Tensor::ones({1, 1, 1, 1}), Tensor::zeros({4}), {1, 2, 2},
                                     NeuralNetwork::Conv2d{});
    check(raises([&] { (void)Layer::conv_windows(conv, {0, 1, 2}, 2, {0, 1}, 2); },
                 Error::wrong_input_in_constructor),
          "conv_windows: windows of output pixels that do not fill the windows");
    const Layer windows = Layer::conv_windows(conv, {0, 1}, 2, {0, 1}, 2);
    check(raises([&] { (void)windows.rows(Tensor::ones({3, 2})); }, Error::dimension_mismatch),
          "conv_windows: rows of the wrong number of windows");
    ChecksScope off(false);
    check(windows.rows(Tensor::ones({1, 2})).shape()[0] == 1, "conv_windows: the checks off");
}

/// A gather needs its indices in range, one bias and one scale entry per output.
void gathers() {
    const Tensor bias = Tensor::zeros({2});
    check(raises([&] { (void)Layer::gather({0, 3}, 3, bias); }, Error::wrong_input_in_constructor),
          "gather: an index out of range");
    check(raises([&] { (void)Layer::gather({0, 1}, 3, Tensor::zeros({3})); },
                 Error::wrong_input_in_constructor),
          "gather: a bias of the wrong size");
    check(raises([&] { (void)Layer::gather({0, 1}, 3, bias, Tensor::ones({3})); },
                 Error::wrong_input_in_constructor),
          "gather: a scale of the wrong size");
    check(raises([&] { (void)Layer::gather_windows({0, 1, 2}, 2, 3, Tensor::zeros({1})); },
                 Error::wrong_input_in_constructor),
          "gather_windows: an index list that does not fill the windows");
    check(raises([&] { (void)Layer::gather_windows({0, 5}, 2, 3, Tensor::zeros({1})); },
                 Error::wrong_input_in_constructor),
          "gather_windows: an index out of range");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    convolution_inputs();
    windows_of_a_convolution();
    gathers();
    return test::finish("conv2d errors");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
