// test_neural_network_display - the block and the JSON of a network, its layers as a table

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: nn/@neuralNetwork/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/terminal.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/identity.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/neural_network/neural_network.h"
#include "testing.h"

#include <cmath>
#include <sstream>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// No colour, Unicode borders.
const terminal::Style kPlain{0, true, false};

/// The block and the JSON object; no code builds the object.
void the_block_the_json_and_the_code(const std::string &b) {
    const NeuralNetwork S({Linear(Tensor({{1.0, -1.0}, {0.5, 2.0}}), Tensor({0.0, 1.0})), ReLU(),
                           Linear(Tensor({{1.0, 1.0}}), Tensor({0.5}))});
    check(display(S.record(), kPlain) ==
              "NeuralNetwork (2 layers, 2 inputs, 1 output):\n"
              "│ layers       layer   kind    inputs   outputs   reads   activation\n"
              "│             ───────────────────────────────────────────────────────\n"
              "│              1       dense   2        2         input   relu\n"
              "│              2       dense   2        1         1       identity\n"
              "╰ parameters  9",
          b + ": the block: " + display(S.record(), kPlain));
    // the JSON object, then the code in the three languages
    check(to_json(S) ==
              "{\"kind\":\"object\",\"type\":\"NeuralNetwork\",\"summary\":\"2 layers, 2 inputs, 1 "
              "output\",\"fields\":{\"layers\":[{\"kind\":\"object\",\"type\":\"Layer\","
              "\"summary\":\"dense\",\"fields\":{\"layer\":1,\"kind\":\"dense\",\"inputs\":2,"
              "\"outputs\":2,\"reads\":\"input\",\"activation\":\"relu\",\"W\":[[1,-1],[0.5,2]],"
              "\"b\":[0,1]}},{\"kind\":\"object\",\"type\":\"Layer\",\"summary\":\"dense\","
              "\"fields\":{\"layer\":2,\"kind\":\"dense\",\"inputs\":2,\"outputs\":1,\"reads\":"
              "\"1\",\"activation\":\"identity\",\"W\":[[1,1]],\"b\":[0.5]}}],\"parameters\":9}}",
          b + ": the JSON: " + to_json(S));
    check(test::raises([&] { (void)print(S, Format::python); }, Error::not_supported),
          b + ": no code builds it");
    // the stream prints the block; the same with the checks off
    std::ostringstream out;
    out << S;
    check(out.str() == display(S.record(), kPlain), b + ": the stream");
    const std::string on = S.display();
    ChecksScope off(false);
    check(S.display() == on, b + ": the same with the checks off");
}

/// A network of 12 layers shows the first and last 3 rows of its table.
void many_layers(const std::string &b) {
    std::vector<AnyLayer> layers{Identity(3)};
    for (int k = 1; k < 12; ++k) {
        layers.insert(layers.end(), {ReLU(), Identity(3)});
    }
    const std::string text = display(NeuralNetwork(layers).record(), kPlain);
    check(text.starts_with("NeuralNetwork (12 layers, 3 inputs, 3 outputs):\n"),
          b + ": the header");
    check(text.find("⋮") != std::string::npos && text.find("12 ") != std::string::npos,
          b + ": the table cut: " + text);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_block_the_json_and_the_code(b);
        many_layers(b);
    });
    return test::finish("neural network display");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
