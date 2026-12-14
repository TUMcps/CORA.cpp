// test_layer_softmax - the softmax layer: exp(x_i - max) / sum_j exp(x_j - max)
//
// The exponential layer, and the softmax of one, two and five values against CORA's formula, at the
// start of a network and after a linear layer; the softmax is two pairs.

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/nonlinear/nnExpLayer.m
// CORA: nn/layers/nonlinear/nnSoftmaxLayer.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/layer/nonlinear/exp.h"
#include "cora/nn/layer/nonlinear/softmax.h"
#include "cora/nn/neural_network/neural_network.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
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

/// The values of n random numbers in [-2, 2].
std::vector<double> aux_random(std::mt19937 &gen, int64_t n) {
    std::uniform_real_distribution<double> d(-2.0, 2.0);
    std::vector<double> x(static_cast<std::size_t>(n), 0.0);
    for (double &v : x) {
        v = d(gen);
    }
    return x;
}

/// The softmax of a point, CORA's exp(x - max) / sum(exp(x - max)).
std::vector<double> aux_softmax(const std::vector<double> &x) {
    // shifted by the largest value, as CORA's
    const double top = *std::max_element(x.begin(), x.end());
    double total = 0;
    for (const double v : x) {
        total += std::exp(v - top);
    }
    std::vector<double> y;
    y.reserve(x.size());
    for (const double v : x) {
        y.push_back(std::exp(v - top) / total);
    }
    return y;
}

void exp_and_softmax(const std::string &b) {
    const NeuralNetwork e({Exp(3)});
    check(test::close(e.evaluate(Tensor({{0.0, 1.0, -2.0}})),
                      std::vector<double>{1.0, std::exp(1.0), std::exp(-2.0)}, 1e-14),
          b + ": exp layer");
    // softmax of one, two and five values against CORA's formula
    std::mt19937 gen(7);
    for (const int64_t n : {1, 2, 5}) {
        const NeuralNetwork s({Softmax(n)});
        check(s.pairs().layers.size() == 2 && s.output_dim() == n,
              b + ": the softmax is two layers");
        const std::vector<double> x = aux_random(gen, n);
        check(test::close(s.evaluate(Tensor::from_data(x, {1, n})), aux_softmax(x), 1e-12),
              b + ": softmax of " + std::to_string(n) + " values");
    }
    // a softmax after a linear layer reads its outputs, a layer after it the softmax's
    const NeuralNetwork chained(
        {Linear(Tensor({{1.0, 0.0}, {0.0, 2.0}}), Tensor({0.0, 0.0})), Softmax()});
    check(test::close(chained.evaluate(Tensor({{0.5, 0.25}})), aux_softmax({0.5, 0.5}), 1e-12),
          b + ": a softmax after a layer");
    check(test::raises([] { Softmax(0); }, Error::wrong_input_in_constructor),
          b + ": a softmax of nothing");
    check(test::raises([] { NeuralNetwork({Softmax()}); }, Error::wrong_input_in_constructor),
          b + ": a softmax at the start without its size");
    {
        // a valid call without checks
        ChecksScope off(false);
        check(NeuralNetwork({Softmax(2)}).pairs().layers.size() == 2,
              b + ": a valid call without checks");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { exp_and_softmax(b); });
    return test::finish("Softmax layer");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
