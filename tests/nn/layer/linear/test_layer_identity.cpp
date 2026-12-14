// test_layer_identity - the identity layer: y = x
//
// The layer is a gather of every input to its own output: a network of it maps a point to itself,
// and an activation at the start of a network gets it as its map; n below 1 is refused.

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/linear/nnIdentityLayer.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/identity.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/neural_network/neural_network.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void the_identity(const std::string &b) {
    const Layer id = Identity(3);
    check(id.inputs() == 3 && id.outputs() == 3 && id.plan, b + ": a gather of three values");
    check(test::close(NeuralNetwork({id}).evaluate(Tensor({{1.0, -2.0, 3.0}})), {1.0, -2.0, 3.0},
                      0.0),
          b + ": a point maps to itself");
    // the map of an activation at the start
    const NeuralNetwork relu({ReLU(3)});
    check(test::close(relu.pairs().layers[0].dense(), id.dense(), 0.0),
          b + ": the map of a ReLU at the start");
}

void wrong_inputs_are_refused(const std::string &b) {
    check(test::raises([] { Identity(0); }, Error::wrong_input_in_constructor), b + ": no values");
    {
        // a valid call without checks
        ChecksScope off(false);
        check(Identity(2).outputs() == 2, b + ": a valid call without checks");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_identity(b);
        wrong_inputs_are_refused(b);
    });
    return test::finish("Identity layer");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
