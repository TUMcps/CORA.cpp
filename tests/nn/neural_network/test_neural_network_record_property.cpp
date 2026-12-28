// test_neural_network_record_property - the texts of random networks and optimizers

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/@neuralNetwork/display.m
// PROPERTY: nn/@neuralNetwork/display.m
// PROPERTY: nn/optim/nnOptimizer.m:print
// PROPERTY: nn/optim/nnSGDOptimizer.m:print
// PROPERTY: nn/optim/nnAdamOptimizer.m:print

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/json.h"
#include "cora/global/rng.h"
#include "cora/global/terminal.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/train/options/optimizer_options.h"
#include "record_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;
using test::record::holds_all;
using test::record::numbers;
using test::record::random;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The number of parameters counted by hand, and every width of a layer in the block.
void networks(Rng &rng, const std::string &b) {
    std::vector<int64_t> widths(3);
    for (int64_t &w : widths) {
        w = 11 + int64_t(rng.uniform(0.0, 80.0));
    }
    const int64_t n = widths[0], h = widths[1], m = widths[2];
    const NeuralNetwork net({Linear(random(rng, {h, n}), random(rng, {h})), ReLU(),
                             Linear(random(rng, {m, h}), random(rng, {m}))});
    const int64_t parameters = n * h + h + h * m + m;
    const Json json = Json::parse(to_json(net.record()));
    check(json.at("fields").at("parameters").integer() == parameters,
          b + ": the parameters: " + json.dump());
    const std::string block = display(net.record(), terminal::Style{0, true, false});
    check(holds_all(numbers(block), {double(n), double(h), double(m)}) &&
              block.find(std::to_string(parameters)) != std::string::npos,
          b + ": the block of the network: " + block);
}

/// The hyperparameters of print, each to the three digits it shows, in their order.
void optimizers(Rng &rng, const std::string &b) {
    const std::vector<double> x = rng.uniform(5, 0.01, 0.9);
    const auto same = [](const std::string &text, const std::vector<double> &want) {
        const std::vector<double> got = numbers(text);
        bool ok = got.size() == want.size();
        for (std::size_t i = 0; ok && i < want.size(); ++i) {
            ok = std::abs(got[i] - want[i]) <= 0.006 * want[i];
        }
        return ok;
    };
    const std::string sgd = OptimizerOptions::sgd(x[0], x[1], x[2]).print();
    check(sgd.rfind("SGD", 0) == 0 && same(sgd, {x[0], x[1]}), b + ": " + sgd);
    const std::string adam = OptimizerOptions::adam(x[0], x[1], x[2], x[3], x[4]).print();
    check(adam.rfind("Adam", 0) == 0 &&
              // the names Beta1 and Beta2 hold no number of their own
              same(adam, {x[0], x[1], x[2], x[3], x[4]}),
          b + ": " + adam);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        Rng rng(14);
        for (int k = 0; k < 4; ++k) {
            networks(rng, b);
            optimizers(rng, b);
        }
    });
    return test::finish("neural network record property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
