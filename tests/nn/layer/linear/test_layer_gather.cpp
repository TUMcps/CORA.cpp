// test_layer_gather - the gather layer: output i is input index[i] times scale[i], plus bias
//
// A reshape, a repeat and a zero; the scale; an index out of range, a bias or a scale of the wrong
// length are refused.

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/other/nnReshapeLayer.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/gather.h"
#include "cora/nn/neural_network/neural_network.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void gathers(const std::string &b) {
    const Tensor x({{1.0, 2.0, 3.0}});
    const Layer moved = Gather({2, 0, 0, -1}, 3, Tensor({0.0, 0.0, 0.0, 0.5}));
    check(test::close(NeuralNetwork({moved}).evaluate(x), {3.0, 1.0, 1.0, 0.5}, 0.0),
          b + ": moved, repeated and zero entries");
    // each output scaled, and the matrix of the scaled gather
    const Layer scaled = Gather({1, 2}, 3, Tensor({0.0, 1.0}), Tensor({2.0, -1.0}));
    check(test::close(NeuralNetwork({scaled}).evaluate(x), {4.0, -2.0}, 0.0),
          b + ": scaled entries");
    check(test::close(scaled.dense(), Tensor({{0.0, 2.0, 0.0}, {0.0, 0.0, -1.0}}), 0.0),
          b + ": its matrix");
}

void wrong_inputs_are_refused(const std::string &b) {
    check(test::raises([] { Gather({0, 3}, 3, Tensor({0.0, 0.0})); },
                       Error::wrong_input_in_constructor),
          b + ": an index out of range");
    // a bias or a scale with an entry per output only
    check(test::raises([] { Gather({0, 1}, 3, Tensor({0.0})); }, Error::wrong_input_in_constructor),
          b + ": a bias of the wrong length");
    check(test::raises([] { Gather({0, 1}, 3, Tensor({0.0, 0.0}), Tensor({1.0})); },
                       Error::wrong_input_in_constructor),
          b + ": a scale of the wrong length");
    {
        // a valid call without checks
        ChecksScope off(false);
        check(Gather({0}, 1, Tensor({0.0})).outputs() == 1, b + ": a valid call without checks");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        gathers(b);
        wrong_inputs_are_refused(b);
    });
    return test::finish("Gather layer");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
