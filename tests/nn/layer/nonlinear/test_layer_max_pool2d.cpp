// test_layer_max_pool2d - the max-pool layer: the maximum of each window
//
// The layer's pairs compute the window maxima (a maximum as b + relu(a - b)) for even and odd
// windows, strides and channels.

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/nonlinear/nnMaxPool2DLayer.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/nonlinear/max_pool2d.h"
#include "cora/nn/neural_network/neural_network.h"
#include "testing.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>


using namespace cora;
using namespace cora::sets;
using namespace cora::nn;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The maximum of every window of an image (C, H, W) in C order, for a pool and a stride.
std::vector<double> aux_max_pool(const std::vector<double> &x, const std::vector<int64_t> &in,
                                 std::array<int64_t, 2> pool, std::array<int64_t, 2> stride) {
    const int64_t ho = (in[1] - pool[0]) / stride[0] + 1, wo = (in[2] - pool[1]) / stride[1] + 1;
    // the quotients
    std::vector<double> y;
    for (int64_t c = 0; c < in[0]; ++c) {
        for (int64_t i = 0; i < ho; ++i) {
            for (int64_t j = 0; j < wo; ++j) {
                double best = -1e300;
                for (int64_t a = 0; a < pool[0]; ++a) {
                    for (int64_t b = 0; b < pool[1]; ++b) {
                        best =
                            std::max(best, x[std::size_t((c * in[1] + i * stride[0] + a) * in[2] +
                                                         j * stride[1] + b)]);
                    }
                }
                y.push_back(best);
            }
        }
    }
    return y;
}

/// The values of n random numbers in [-2, 2].
std::vector<double> aux_random(std::mt19937 &gen, int64_t n) {
    std::uniform_real_distribution<double> d(-2.0, 2.0);
    std::vector<double> x(static_cast<std::size_t>(n), 0.0);
    for (double &v : x) {
        v = d(gen);
    }
    return x;
}

void max_pool(const std::string &b) {
    // windows, strides and inputs: even and odd window sizes, channels, a 1 x 1 window
    std::mt19937 gen(11);
    struct Case {
        std::vector<int64_t> in;
        std::array<int64_t, 2> pool, stride;
    };
    for (const Case &k : std::vector<Case>{{{1, 4, 4}, {2, 2}, {0, 0}},
                                           {{2, 3, 4}, {2, 2}, {1, 2}},
                                           {{1, 3, 3}, {3, 3}, {0, 0}},
                                           {{2, 2, 5}, {1, 3}, {1, 1}},
                                           {{1, 3, 3}, {1, 1}, {0, 0}}}) {
        // the block against the window maxima of a random image
        const NeuralNetwork nn({MaxPool2d(k.pool, k.in, k.stride)});
        const std::array<int64_t, 2> st = k.stride[0] > 0 ? k.stride : k.pool;
        const std::vector<double> x = aux_random(gen, k.in[0] * k.in[1] * k.in[2]);
        const std::vector<double> want = aux_max_pool(x, k.in, k.pool, st);
        check(test::close(nn.evaluate(Tensor::from_data(x, {1, int64_t(x.size())})), want, 1e-12),
              b + ": max pool of " + std::to_string(k.pool[0]) + " x " + std::to_string(k.pool[1]) +
                  " windows");
    }
    check(test::raises([] { MaxPool2d({4, 4}, {1, 3, 3}); }, Error::wrong_input_in_constructor),
          b + ": a pool larger than the image");
    {
        // valid calls without checks
        ChecksScope off(false);
        check(NeuralNetwork({MaxPool2d({2, 2}, {1, 2, 2})}).pairs().layers.size() == 4,
              b + ": a valid call without checks");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { max_pool(b); });
    return test::finish("MaxPool2d layer");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
