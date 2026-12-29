// test_lean_nn_activation_box - the image of intervals under the activations against CORALean
//
// priv_activation_box against nnLayer.activationImage, which holds every value of the activation
// on the interval (ActivationName.image_mem) and at nearest is made of the machine's values: every
// activation with a name, on intervals of one sign, across zero, across peaks of sine and cosine,
// wider than a period and of one point. The oracle has no -0, so both sides read it as 0.

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/neuralNetwork/activation_box

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "nn/neural_network/private/priv_layers.h"
#include "nn_graph_testing.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::nn;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Intervals (n) as their ends: random ones of widths up to 8, then fixed ones around zero, the
/// peaks of sine and cosine, more than a period and points.
std::pair<Tensor, Tensor> aux_intervals(oracle::Random &rnd) {
    std::vector<double> l = (rnd.matrix(1, 24) * 4.0).data(),
                        w = (rnd.matrix(1, 24).abs() * 4.0).data(), u(24);
    for (std::size_t i = 0; i < 24; ++i) {
        u[i] = l[i] + (i % 2 == 0 ? w[i] : w[i] / 16);
    }
    // the fixed intervals after the random ones
    for (const auto &[a, b] : std::vector<std::pair<double, double>>{{-1.0, 2.0},
                                                                     {-2.0, 1.0},
                                                                     {0.0, 1.0},
                                                                     {-1.0, 0.0},
                                                                     {0.5, 1.5},
                                                                     {1.0, 2.0},
                                                                     {1.5, 1.7},
                                                                     {4.6, 4.8},
                                                                     {3.0, 3.3},
                                                                     {-0.2, 0.3},
                                                                     {-9.0, 0.5},
                                                                     {2.0, 9.0},
                                                                     {0.7, 0.7},
                                                                     {-3.0, -3.0}}) {
        l.push_back(a);
        u.push_back(b);
    }
    const int64_t n = int64_t(l.size());
    return {Tensor::from_data(l, {n}), Tensor::from_data(u, {n})};
}

/// Every activation with a name: the box of CORA.cpp is the oracle's image, bit for bit.
void aux_check_images(oracle::Random &rnd) {
    for (const Activation a :
         {Activation::identity, Activation::relu, Activation::sigmoid, Activation::tanh,
          Activation::exp, Activation::sin, Activation::cos, Activation::reciprocal,
          Activation::square, Activation::cube, Activation::sign, Activation::floor}) {
        // random intervals anew in each trial, the fixed ones with them
        for (int trial = 0; trial < 5; ++trial) {
            const auto [l, u] = aux_intervals(rnd);
            const int64_t n = l.shape()[0];
            const auto [lo, hi] = priv_activation_box(a, l, u);
            const auto [ref_lo, ref_hi] =
                lean::ask("nnLayer.activationImage", {{"activation", aux_activation(a)},
                                                      {"l", lean::Tensor(l.reshape({n, 1}))},
                                                      {"u", lean::Tensor(u.reshape({n, 1}))}})
                    .get<lean::Interval>("image")
                    .gather();
            const std::string what = "the image of " + aux_activation(a);
            oracle::check(what + " inf", lo.reshape({n, 1}) + 0.0, ref_lo + 0.0);
            oracle::check(what + " sup", hi.reshape({n, 1}) + 0.0, ref_hi + 0.0);
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("nnLayer.activationImage", aux_check_images);
    return test::finish("lean nn activation box");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
