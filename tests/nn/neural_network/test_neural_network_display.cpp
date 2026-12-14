// test_neural_network_display - the table, graph, Mermaid, DOT and JSON of a network
//
// The layers as given as a table, a composite's paths nested, the merge a row of its own.

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   14-December-2026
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
#include "cora/nn/layer/linear/conv2d.h"
#include "cora/nn/layer/linear/identity.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/layer/other/composite.h"
#include "cora/nn/neural_network/neural_network.h"
#include "testing.h"

#include <cstdint>
#include <cstdio>
#include <optional>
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

/// 24-bit colours on a dark background.
const terminal::Style kColour{16777216, true, false};

/// No colour, ASCII borders.
const terminal::Style kAscii{0, false, false};

/// The options of the goldens: at most 20 rows, a drawing of up to 100 columns.
const DisplayOptions kWide{20, 100};

/// A linear layer (out, in) of ones.
Linear aux_linear(int64_t out, int64_t in) {
    return {Tensor::ones({out, in}), Tensor::zeros({out})};
}

/// The residual network of the issue: a block of two linear layers around a ReLU, added to the
/// identity, between ReLUs.
NeuralNetwork aux_residual() {
    return NeuralNetwork(
        {aux_linear(16, 4), ReLU(),
         Composite({{aux_linear(16, 16), ReLU(), aux_linear(16, 16)}, {}}, Aggregation::add),
         ReLU(), aux_linear(2, 16)});
}

/// The network of three paths of the issue, concatenated: a linear layer and a ReLU, a linear
/// layer, the identity.
NeuralNetwork aux_concat() {
    return NeuralNetwork(
        {aux_linear(16, 4), ReLU(),
         Composite({{aux_linear(8, 16), ReLU()}, {aux_linear(4, 16)}, {}}, Aggregation::concat),
         aux_linear(2, 28)});
}

/// Whether a text is its golden; prints it if not, to update the golden by hand.
bool aux_same(const std::string &actual, const std::string &golden, const std::string &what) {
    if (actual != golden) {
        std::printf("=== %s\n%s\n=== end\n", what.c_str(), actual.c_str());
    }
    return actual == golden;
}

/// The block and the JSON object of a small network; no code builds the object.
void the_block_the_json_and_the_code(const std::string &b) {
    const NeuralNetwork S({Linear(Tensor({{1.0, -1.0}, {0.5, 2.0}}), Tensor({0.0, 1.0})), ReLU(),
                           Linear(Tensor({{1.0, 1.0}}), Tensor({0.5}))});
    // the block: the input, a row per layer, the output
    check(aux_same(display(S.record(), kPlain, kWide),
                   "NeuralNetwork (3 layers, 2 inputs, 1 output):\n"
                   "│ inputs      x (2)\n"
                   "│ layers      #  class   name      shape\n"
                   "│             1  Linear  linear_1  (2 → 2)\n"
                   "│             2  ReLU    relu_2    (2)\n"
                   "│             3  Linear  linear_3  (2 → 1)\n"
                   "│ outputs     y (1)\n"
                   "╰ parameters  9",
                   "small block"),
          b + ": the block");
    // the JSON object, with W and b of each dense layer and the edges
    check(
        aux_same(
            to_json(S),
            "{\"kind\":\"object\",\"type\":\"NeuralNetwork\",\"summary\":\"3 layers, 2 inputs, 1 "
            "output\",\"fields\":{\"inputs\":[{\"kind\":\"object\",\"type\":\"Input\",\"summary\":"
            "\"\",\"fields\":{\"name\":\"x\",\"shape\":\"2\"}}],\"layers\":[{\"kind\":\"object\","
            "\"type\":\"Layer\",\"summary\":\"Linear\",\"fields\":{\"index\":\"1\",\"class\":"
            "\"Linear\",\"name\":\"linear_1\",\"shape\":\"2 → "
            "2\",\"inputs\":\"2\",\"outputs\":\"2\",\"parent\":\"\",\"path\":0,\"W\":[[1,-1],[0.5,"
            "2]],\"b\":[0,1]}},{\"kind\":\"object\",\"type\":\"Layer\",\"summary\":\"ReLU\","
            "\"fields\":{\"index\":\"2\",\"class\":\"ReLU\",\"name\":\"relu_2\",\"shape\":\"2\","
            "\"inputs\":\"2\",\"outputs\":\"2\",\"parent\":\"\",\"path\":0}},{\"kind\":\"object\","
            "\"type\":\"Layer\",\"summary\":\"Linear\",\"fields\":{\"index\":\"3\",\"class\":"
            "\"Linear\",\"name\":\"linear_3\",\"shape\":\"2 → "
            "1\",\"inputs\":\"2\",\"outputs\":\"1\",\"parent\":\"\",\"path\":0,\"W\":[[1,1]],\"b\":"
            // the output, then the edges
            "[0.5]}}],\"outputs\":[{\"kind\":\"object\",\"type\":\"Output\",\"summary\":\"\","
            "\"fields\":{\"name\":\"y\",\"shape\":\"1\"}}],\"parameters\":9,\"edges\":[{\"kind\":"
            "\"object\",\"type\":\"Edge\",\"summary\":\"\",\"fields\":{\"from\":\"x\",\"to\":"
            "\"linear_1\",\"label\":\"\"}},{\"kind\":\"object\",\"type\":\"Edge\",\"summary\":\"\","
            "\"fields\":{\"from\":\"linear_1\",\"to\":\"relu_2\",\"label\":\"\"}},{\"kind\":"
            "\"object\",\"type\":\"Edge\",\"summary\":\"\",\"fields\":{\"from\":\"relu_2\",\"to\":"
            "\"linear_3\",\"label\":\"\"}},{\"kind\":\"object\",\"type\":\"Edge\",\"summary\":\"\","
            "\"fields\":{\"from\":\"linear_3\",\"to\":\"y\",\"label\":\"\"}}]}}",
            "small json"),
        b + ": the JSON");
    check(test::raises([&] { (void)print(S, Format::python); }, Error::not_supported),
          b + ": no code builds it");
    // the stream prints the block; the same with the checks off
    std::ostringstream out;
    out << S;
    check(out.str() == display(S.record(), kPlain), b + ": the stream");
    const std::string on = S.display(), drawn = S.graph();
    ChecksScope off(false);
    check(S.display() == on && S.graph() == drawn, b + ": the same with the checks off");
}

/// The residual network: its table and its graph, plain and in colour.
void a_residual_network(const std::string &b) {
    const Record r = aux_residual().record();
    // the table: the composite, its paths nested, the merge a row of its own
    check(aux_same(display(r, kPlain, kWide),
                   "NeuralNetwork (5 layers, 4 inputs, 2 outputs):\n"
                   "│ inputs   x (4)\n"
                   "│ layers   #    class      name         shape\n"
                   "│          1    Linear     linear_1     (4 → 16)\n"
                   "│          2    ReLU       relu_2       (16)\n"
                   "│          3    Composite  composite_3  (16 → 16)\n"
                   "│                 path 1\n"
                   "│          3.1    Linear   linear_3.1   (16 → 16)\n"
                   "│          3.2    ReLU     relu_3.2     (16)\n"
                   "│          3.3    Linear   linear_3.3   (16 → 16)\n"
                   "│                 path 2   identity     (16)\n"
                   "│          3      Add      add_3        (16, 16 → 16)\n"
                   "│          4    ReLU       relu_4       (16)\n"
                   "│          5    Linear     linear_5     (16 → 2)\n"
                   "╰ outputs  y (2)",
                   "residual table"),
          b + ": the table");
    // the same in colour: the headings dim, the shapes muted
    check(
        aux_same(
            display(r, kColour, kWide),
            "\x1b[1m\x1b[38;2;69;150;255mNeuralNetwork\x1b[0m\x1b[0m\x1b[1m (5 layers, 4 "
            "inputs, 2 outputs):\x1b[0m\n"
            "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128minputs \x1b[0m  x "
            "\x1b[38;2;107;114;128m(4)\x1b[0m\n"
            "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128mlayers \x1b[0m  "
            "\x1b[38;2;107;114;128m#    class      "
            "name         shape\x1b[0m\n"
            "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128m       \x1b[0m  1    Linear     "
            "linear_1 "
            "    \x1b[38;2;107;114;128m(4 → 16)\x1b[0m\n"
            "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128m       \x1b[0m  2    ReLU       "
            "relu_2   "
            "    \x1b[38;2;107;114;128m(16)\x1b[0m\n"
            "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128m       \x1b[0m  3    Composite  "
            // the composite, its paths and its merge
            "composite_3  \x1b[38;2;107;114;128m(16 → 16)\x1b[0m\n"
            "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128m       \x1b[0m         path 1\n"
            "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128m       \x1b[0m  3.1    Linear   "
            "linear_3.1   \x1b[38;2;107;114;128m(16 → 16)\x1b[0m\n"
            "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128m       \x1b[0m  3.2    ReLU     "
            "relu_3.2 "
            "    \x1b[38;2;107;114;128m(16)\x1b[0m\n"
            "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128m       \x1b[0m  3.3    Linear   "
            "linear_3.3   \x1b[38;2;107;114;128m(16 → 16)\x1b[0m\n"
            "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128m       \x1b[0m         path 2   "
            "identity "
            "    \x1b[38;2;107;114;128m(16)\x1b[0m\n"
            "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128m       \x1b[0m  3      Add      "
            "add_3    "
            "    \x1b[38;2;107;114;128m(16, 16 → 16)\x1b[0m\n"
            // the layers after the merge
            "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128m       \x1b[0m  4    ReLU       "
            "relu_4   "
            "    \x1b[38;2;107;114;128m(16)\x1b[0m\n"
            "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128m       \x1b[0m  5    Linear     "
            "linear_5 "
            "    \x1b[38;2;107;114;128m(16 → 2)\x1b[0m\n"
            "\x1b[38;2;107;114;128m╰\x1b[0m \x1b[38;2;107;114;128moutputs\x1b[0m  y "
            "\x1b[38;2;107;114;128m(2)\x1b[0m",
            "residual table colour"),
        b + ": the table in colour");
    // the graph: the path and the identity side by side, both onto the merge box
    check(aux_same(graph(r, kPlain, kWide),
                   "NeuralNetwork graph:\n"
                   "  x (4)\n"
                   "  │\n"
                   "  linear_1 (4 → 16)\n"
                   "  │\n"
                   "  relu_2 (16)\n"
                   "  ├──────────────────────┐  composite_3 · add\n"
                   "  │                      │\n"
                   "  linear_3.1 (16 → 16)   identity\n"
                   "  │                      │\n"
                   "  relu_3.2 (16)          │\n"
                   "  │                      │\n"
                   "  linear_3.3 (16 → 16)   │\n"
                   "  │                      │\n"
                   "  ▼                      ▼\n"
                   "  ┌──────────────────────┐\n"
                   "  │ add_3 (16, 16 → 16)  │\n"
                   "  ├──────────────────────┘\n"
                   "  │\n"
                   // after the merge box
                   "  relu_4 (16)\n"
                   "  │\n"
                   "  linear_5 (16 → 2)\n"
                   "  │\n"
                   "  y (2)",
                   "residual graph"),
          b + ": the graph");
    // the same in colour: the lines and shapes muted
    check(
        aux_same(
            graph(r, kColour, kWide),
            "\x1b[1m\x1b[38;2;69;150;255mNeuralNetwork\x1b[0m\x1b[0m\x1b[1m graph:\x1b[0m\n"
            "  x \x1b[38;2;107;114;128m(4)\x1b[0m\n"
            "  \x1b[38;2;107;114;128m│\x1b[0m\n"
            "  linear_1 \x1b[38;2;107;114;128m(4 → 16)\x1b[0m\n"
            "  \x1b[38;2;107;114;128m│\x1b[0m\n"
            "  relu_2 \x1b[38;2;107;114;128m(16)\x1b[0m\n"
            "  \x1b[38;2;107;114;128m├──────────────────────┐\x1b[0m  "
            // the split into the paths, labelled
            "\x1b[38;2;107;114;128mcomposite_3 · add\x1b[0m\n"
            "  \x1b[38;2;107;114;128m│\x1b[0m                      \x1b[38;2;107;114;128m│\x1b[0m\n"
            "  linear_3.1 \x1b[38;2;107;114;128m(16 → 16)\x1b[0m   identity\n"
            "  \x1b[38;2;107;114;128m│\x1b[0m                      \x1b[38;2;107;114;128m│\x1b[0m\n"
            "  relu_3.2 \x1b[38;2;107;114;128m(16)\x1b[0m          \x1b[38;2;107;114;128m│\x1b[0m\n"
            "  \x1b[38;2;107;114;128m│\x1b[0m                      \x1b[38;2;107;114;128m│\x1b[0m\n"
            "  linear_3.3 \x1b[38;2;107;114;128m(16 → 16)\x1b[0m   \x1b[38;2;107;114;128m│\x1b[0m\n"
            "  \x1b[38;2;107;114;128m│\x1b[0m                      \x1b[38;2;107;114;128m│\x1b[0m\n"
            "  \x1b[38;2;107;114;128m▼\x1b[0m                      \x1b[38;2;107;114;128m▼\x1b[0m\n"
            "  \x1b[38;2;107;114;128m┌──────────────────────┐\x1b[0m\n"
            "  \x1b[38;2;107;114;128m│\x1b[0m add_3 \x1b[38;2;107;114;128m(16, 16 → 16)\x1b[0m  "
            // the layers after the merge
            "\x1b[38;2;107;114;128m│\x1b[0m\n"
            "  \x1b[38;2;107;114;128m├──────────────────────┘\x1b[0m\n"
            "  \x1b[38;2;107;114;128m│\x1b[0m\n"
            // after the merge box
            "  relu_4 \x1b[38;2;107;114;128m(16)\x1b[0m\n"
            "  \x1b[38;2;107;114;128m│\x1b[0m\n"
            "  linear_5 \x1b[38;2;107;114;128m(16 → 2)\x1b[0m\n"
            "  \x1b[38;2;107;114;128m│\x1b[0m\n"
            "  y \x1b[38;2;107;114;128m(2)\x1b[0m",
            "residual graph colour"),
        b + ": the graph in colour");
    // the same without Unicode
    check(aux_same(graph(r, kAscii, kWide),
                   "NeuralNetwork graph:\n"
                   "  x (4)\n"
                   "  |\n"
                   "  linear_1 (4 -> 16)\n"
                   "  |\n"
                   "  relu_2 (16)\n"
                   "  +-----------------------+  composite_3 - add\n"
                   "  |                       |\n"
                   "  linear_3.1 (16 -> 16)   identity\n"
                   "  |                       |\n"
                   "  relu_3.2 (16)           |\n"
                   "  |                       |\n"
                   "  linear_3.3 (16 -> 16)   |\n"
                   "  |                       |\n"
                   "  v                       v\n"
                   "  +-----------------------+\n"
                   "  | add_3 (16, 16 -> 16)  |\n"
                   "  +-----------------------+\n"
                   "  |\n"
                   // after the merge box
                   "  relu_4 (16)\n"
                   "  |\n"
                   "  linear_5 (16 -> 2)\n"
                   "  |\n"
                   "  y (2)",
                   "residual graph ascii"),
          b + ": the graph in ASCII");
}

/// The network of three paths: its table, its graph plain and in colour, Mermaid and DOT.
void a_network_of_three_paths(const std::string &b) {
    const NeuralNetwork net = aux_concat();
    const Record r = net.record();
    // the table: three paths, the last the identity
    check(aux_same(display(r, kPlain, kWide),
                   "NeuralNetwork (4 layers, 4 inputs, 2 outputs):\n"
                   "│ inputs   x (4)\n"
                   "│ layers   #    class      name         shape\n"
                   "│          1    Linear     linear_1     (4 → 16)\n"
                   "│          2    ReLU       relu_2       (16)\n"
                   "│          3    Composite  composite_3  (16 → 28)\n"
                   "│                 path 1\n"
                   "│          3.1    Linear   linear_3.1   (16 → 8)\n"
                   "│          3.2    ReLU     relu_3.2     (8)\n"
                   "│                 path 2\n"
                   "│          3.3    Linear   linear_3.3   (16 → 4)\n"
                   "│                 path 3   identity     (16)\n"
                   "│          3      Concat   concat_3     (8, 4, 16 → 28)\n"
                   "│          4    Linear     linear_4     (28 → 2)\n"
                   "╰ outputs  y (2)",
                   "concat table"),
          b + ": the table");
    // the same in colour
    check(
        aux_same(
            display(r, kColour, kWide),
            "\x1b[1m\x1b[38;2;69;150;255mNeuralNetwork\x1b[0m\x1b[0m\x1b[1m (4 layers, 4 "
            "inputs, 2 outputs):\x1b[0m\n"
            "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128minputs \x1b[0m  x "
            "\x1b[38;2;107;114;128m(4)\x1b[0m\n"
            "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128mlayers \x1b[0m  "
            "\x1b[38;2;107;114;128m#    class      "
            "name         shape\x1b[0m\n"
            "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128m       \x1b[0m  1    Linear     "
            "linear_1 "
            "    \x1b[38;2;107;114;128m(4 → 16)\x1b[0m\n"
            "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128m       \x1b[0m  2    ReLU       "
            "relu_2   "
            "    \x1b[38;2;107;114;128m(16)\x1b[0m\n"
            "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128m       \x1b[0m  3    Composite  "
            // the composite, its paths and its merge
            "composite_3  \x1b[38;2;107;114;128m(16 → 28)\x1b[0m\n"
            "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128m       \x1b[0m         path 1\n"
            "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128m       \x1b[0m  3.1    Linear   "
            "linear_3.1   \x1b[38;2;107;114;128m(16 → 8)\x1b[0m\n"
            "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128m       \x1b[0m  3.2    ReLU     "
            "relu_3.2 "
            "    \x1b[38;2;107;114;128m(8)\x1b[0m\n"
            "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128m       \x1b[0m         path 2\n"
            "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128m       \x1b[0m  3.3    Linear   "
            "linear_3.3   \x1b[38;2;107;114;128m(16 → 4)\x1b[0m\n"
            "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128m       \x1b[0m         path 3   "
            "identity "
            "    \x1b[38;2;107;114;128m(16)\x1b[0m\n"
            "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128m       \x1b[0m  3      Concat   "
            "concat_3 "
            "    \x1b[38;2;107;114;128m(8, 4, 16 → 28)\x1b[0m\n"
            // the layers after the merge
            "\x1b[38;2;107;114;128m│\x1b[0m \x1b[38;2;107;114;128m       \x1b[0m  4    Linear     "
            "linear_4 "
            "    \x1b[38;2;107;114;128m(28 → 2)\x1b[0m\n"
            "\x1b[38;2;107;114;128m╰\x1b[0m \x1b[38;2;107;114;128moutputs\x1b[0m  y "
            "\x1b[38;2;107;114;128m(2)\x1b[0m",
            "concat table colour"),
        b + ": the table in colour");
    // the graph: three columns onto one merge box
    check(aux_same(graph(r, kPlain, kWide),
                   "NeuralNetwork graph:\n"
                   "  x (4)\n"
                   "  │\n"
                   "  linear_1 (4 → 16)\n"
                   "  │\n"
                   "  relu_2 (16)\n"
                   // the split into the three paths
                   "  ├─────────────────────┬─────────────────────┐  composite_3 · concat\n"
                   "  │                     │                     │\n"
                   "  linear_3.1 (16 → 8)   linear_3.3 (16 → 4)   identity\n"
                   "  │                     │                     │\n"
                   "  relu_3.2 (8)          │                     │\n"
                   "  │                     │                     │\n"
                   "  ▼                     ▼                     ▼\n"
                   "  ┌───────────────────────────────────────────┐\n"
                   "  │ concat_3 (8, 4, 16 → 28)                  │\n"
                   "  ├───────────────────────────────────────────┘\n"
                   "  │\n"
                   "  linear_4 (28 → 2)\n"
                   "  │\n"
                   "  y (2)",
                   "concat graph"),
          b + ": the graph");
    // the same in colour
    check(aux_same(
              graph(r, kColour, kWide),
              "\x1b[1m\x1b[38;2;69;150;255mNeuralNetwork\x1b[0m\x1b[0m\x1b[1m graph:\x1b[0m\n"
              "  x \x1b[38;2;107;114;128m(4)\x1b[0m\n"
              "  \x1b[38;2;107;114;128m│\x1b[0m\n"
              "  linear_1 \x1b[38;2;107;114;128m(4 → 16)\x1b[0m\n"
              "  \x1b[38;2;107;114;128m│\x1b[0m\n"
              "  relu_2 \x1b[38;2;107;114;128m(16)\x1b[0m\n"
              "  \x1b[38;2;107;114;128m├─────────────────────┬─────────────────────┐\x1b[0m  "
              // the split into the paths, labelled
              "\x1b[38;2;107;114;128mcomposite_3 · concat\x1b[0m\n"
              "  \x1b[38;2;107;114;128m│\x1b[0m                     \x1b[38;2;107;114;128m│\x1b[0m "
              "                    \x1b[38;2;107;114;128m│\x1b[0m\n"
              "  linear_3.1 \x1b[38;2;107;114;128m(16 → 8)\x1b[0m   linear_3.3 "
              "\x1b[38;2;107;114;128m(16 → 4)\x1b[0m   identity\n"
              "  \x1b[38;2;107;114;128m│\x1b[0m                     \x1b[38;2;107;114;128m│\x1b[0m "
              "                    \x1b[38;2;107;114;128m│\x1b[0m\n"
              "  relu_3.2 \x1b[38;2;107;114;128m(8)\x1b[0m          \x1b[38;2;107;114;128m│\x1b[0m "
              "                    \x1b[38;2;107;114;128m│\x1b[0m\n"
              "  \x1b[38;2;107;114;128m│\x1b[0m                     \x1b[38;2;107;114;128m│\x1b[0m "
              "                    \x1b[38;2;107;114;128m│\x1b[0m\n"
              "  \x1b[38;2;107;114;128m▼\x1b[0m                     \x1b[38;2;107;114;128m▼\x1b[0m "
              // the paths end in arrows on the merge box
              "                    \x1b[38;2;107;114;128m▼\x1b[0m\n"
              "  \x1b[38;2;107;114;128m┌───────────────────────────────────────────┐\x1b[0m\n"
              "  \x1b[38;2;107;114;128m│\x1b[0m concat_3 \x1b[38;2;107;114;128m(8, 4, 16 → "
              "28)\x1b[0m                  \x1b[38;2;107;114;128m│\x1b[0m\n"
              "  \x1b[38;2;107;114;128m├───────────────────────────────────────────┘\x1b[0m\n"
              "  \x1b[38;2;107;114;128m│\x1b[0m\n"
              "  linear_4 \x1b[38;2;107;114;128m(28 → 2)\x1b[0m\n"
              "  \x1b[38;2;107;114;128m│\x1b[0m\n"
              "  y \x1b[38;2;107;114;128m(2)\x1b[0m",
              "concat graph colour"),
          b + ": the graph in colour");
    // Mermaid: the composite a subgraph, the merge a node of its own
    check(aux_same(print(net, Format::mermaid),
                   "flowchart TD\n"
                   "  x[\"x (4)\"] --> linear_1[\"linear_1 (4 → 16)\"]\n"
                   "  linear_1 --> relu_2[\"relu_2 (16)\"]\n"
                   "  subgraph composite_3[\"composite_3 · concat\"]\n"
                   "    linear_3_1[\"linear_3.1 (16 → 8)\"] --> relu_3_2[\"relu_3.2 (8)\"]\n"
                   "    linear_3_3[\"linear_3.3 (16 → 4)\"]\n"
                   "  end\n"
                   "  relu_2 --> linear_3_1\n"
                   "  relu_2 --> linear_3_3\n"
                   "  relu_2 -- identity --> concat_3[\"concat_3 (8, 4, 16 → 28)\"]\n"
                   "  relu_3_2 --> concat_3\n"
                   "  linear_3_3 --> concat_3\n"
                   "  concat_3 --> linear_4[\"linear_4 (28 → 2)\"]\n"
                   "  linear_4 --> y[\"y (2)\"]\n"
                   "",
                   "concat mermaid"),
          b + ": Mermaid");
    // DOT: the composite a cluster, then the edges
    check(aux_same(print(net, Format::dot),
                   "digraph NeuralNetwork {\n"
                   "  rankdir=TB; node [shape=box, fontname=\"Helvetica\"];\n"
                   "  x [label=\"x (4)\"];\n"
                   "  linear_1 [label=\"linear_1 (4 → 16)\"];\n"
                   "  relu_2 [label=\"relu_2 (16)\"];\n"
                   "  subgraph cluster_composite_3 { label=\"composite_3 · concat\";\n"
                   "    linear_3_1 [label=\"linear_3.1 (16 → 8)\"];\n"
                   "    relu_3_2 [label=\"relu_3.2 (8)\"];\n"
                   "    linear_3_3 [label=\"linear_3.3 (16 → 4)\"];\n"
                   "  }\n"
                   "  concat_3 [label=\"concat_3 (8, 4, 16 → 28)\"];\n"
                   "  linear_4 [label=\"linear_4 (28 → 2)\"];\n"
                   "  y [label=\"y (2)\"];\n"
                   // the edges, one per line, the identity labelled
                   "  x -> linear_1;\n"
                   "  linear_1 -> relu_2;\n"
                   "  relu_2 -> linear_3_1;\n"
                   "  linear_3_1 -> relu_3_2;\n"
                   "  relu_2 -> linear_3_3;\n"
                   "  relu_2 -> concat_3 [label=\"identity\"];\n"
                   "  relu_3_2 -> concat_3;\n"
                   "  linear_3_3 -> concat_3;\n"
                   "  concat_3 -> linear_4;\n"
                   "  linear_4 -> y;\n"
                   "}\n"
                   "",
                   "concat dot"),
          b + ": DOT");
    // the JSON object begins with the inputs and the layers
    check(aux_same(
              to_json(net).substr(0, 400),
              "{\"kind\":\"object\",\"type\":\"NeuralNetwork\",\"summary\":\"4 layers, 4 inputs, 2 "
              "outputs\",\"fields\":{\"inputs\":[{\"kind\":\"object\",\"type\":\"Input\","
              "\"summary\":\"\",\"fields\":{\"name\":\"x\",\"shape\":\"4\"}}],\"layers\":[{"
              "\"kind\":\"object\",\"type\":\"Layer\",\"summary\":\"Linear\",\"fields\":{\"index\":"
              "\"1\",\"class\":\"Linear\",\"name\":\"linear_1\",\"shape\":\"4 → "
              "16\",\"inputs\":\"4\",\"outputs\":\"16\",\"parent\":\"\",\"path\":0,\"W\":[[1,1,1,1]"
              ",[1,1,1,1],[1,1,1",
              "concat json"),
          b + ": the JSON");
}

/// A drawing wider than allowed, and a graph whose edges cross its paths, are one line each that
/// names the Mermaid and DOT forms; Mermaid still draws the graph.
void what_the_terminal_does_not_draw(const std::string &b) {
    // narrower than the drawing: one line instead
    check(aux_same(graph(aux_concat().record(), kPlain, {20, 40}),
                   "NeuralNetwork graph: it is wider than the terminal (69 > 40 columns); its "
                   "Mermaid or DOT form draws it (format \"mermaid\" or \"dot\")",
                   "too wide"),
          b + ": too wide");
    // a residual connection from the input, as a network read from ONNX has
    Layer skip{Tensor::eye(2), Tensor::zeros({2})};
    skip.residuals.push_back({-1, nullptr});
    const NeuralNetwork net(cora::nn::detail::Pairs{}, {aux_linear(2, 2), skip},
                            {Activation::relu, Activation::identity});
    // edges across the paths: one line instead
    check(aux_same(graph(net.record(), kPlain, kWide),
                   "NeuralNetwork graph: its edges cross its paths, which the terminal does not "
                   "draw; its Mermaid or DOT form draws it (format \"mermaid\" or \"dot\")",
                   "crossing"),
          b + ": crossing");
    // Mermaid draws it
    check(aux_same(print(net, Format::mermaid),
                   "flowchart TD\n"
                   "  x[\"x (2)\"] --> linear_1[\"linear_1 (2 → 2)\"]\n"
                   "  linear_1 --> relu_2[\"relu_2 (2)\"]\n"
                   "  x --> layer_3[\"layer_3 (2 → 2)\"]\n"
                   "  relu_2 --> layer_3\n"
                   "  layer_3 --> y[\"y (2)\"]\n"
                   "",
                   "crossing mermaid"),
          b + ": crossing in Mermaid");
    // no graph: Mermaid and DOT are refused
    const Record bare{.type = "Thing"};
    check(test::raises([&] { (void)print(bare, Format::dot); }, Error::not_supported),
          b + ": no graph, no DOT");
}

/// A convolution shows its shapes (channels × height × width).
void a_convolution_shows_its_shapes(const std::string &b) {
    const NeuralNetwork net({Conv2d(Tensor::ones({2, 1, 2, 2}), Tensor::zeros({8}), {1, 3, 3}),
                             ReLU(), aux_linear(1, 8)});
    // the table: channels × height × width
    check(aux_same(display(net.record(), kPlain, kWide),
                   "NeuralNetwork (3 layers, 9 inputs, 1 output):\n"
                   "│ inputs   x (1×3×3)\n"
                   "│ layers   #  class   name      shape\n"
                   "│          1  Conv2d  conv2d_1  (1×3×3 → 2×2×2)\n"
                   "│          2  ReLU    relu_2    (2×2×2)\n"
                   "│          3  Linear  linear_3  (8 → 1)\n"
                   "╰ outputs  y (1)",
                   "conv table"),
          b + ": the table");
    // the graph of a chain
    check(aux_same(graph(net.record(), kPlain, kWide),
                   "NeuralNetwork graph:\n"
                   "  x (1×3×3)\n"
                   "  │\n"
                   "  conv2d_1 (1×3×3 → 2×2×2)\n"
                   "  │\n"
                   "  relu_2 (2×2×2)\n"
                   "  │\n"
                   "  linear_3 (8 → 1)\n"
                   "  │\n"
                   "  y (1)",
                   "conv graph"),
          b + ": the graph");
}

/// A network of 23 layers shows the first and last 10 rows of its table and names the option that
/// shows them all; the option, and the global default, show every row.
void many_layers(const std::string &b) {
    std::vector<AnyLayer> layers{Identity(3)};
    for (int k = 1; k < 12; ++k) {
        layers.insert(layers.end(), {ReLU(), Identity(3)});
    }
    // the first and the last 10 rows, the line between names the option
    const NeuralNetwork net(layers);
    const std::string text = display(net.record(), kPlain, kWide);
    check(text.starts_with("NeuralNetwork (23 layers, 3 inputs, 3 outputs):\n"),
          b + ": the header: " + text);
    check(text.find("⋮ 3 more layers (max_rows)\n") != std::string::npos &&
              text.find("identity_23") != std::string::npos &&
              text.find("identity_11") == std::string::npos,
          b + ": the table cut: " + text);
    // every row: by the option, or by the global default
    const std::string all = display(net.record(), kPlain, {std::nullopt, 100});
    check(all.find("identity_11") != std::string::npos &&
              all.find("more layers") == std::string::npos,
          b + ": every row");
    set_display_options({std::nullopt, 0});
    check(net.display() ==
              display(net.record(), terminal::style(terminal::Stream::out), {std::nullopt, 0}),
          b + ": every row by the global default");
    set_display_options({});
    check(display_options().max_rows == 20, b + ": the defaults again");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_block_the_json_and_the_code(b);
        a_residual_network(b);
        a_network_of_three_paths(b);
        what_the_terminal_does_not_draw(b);
        a_convolution_shows_its_shapes(b);
        many_layers(b);
    });
    return test::finish("neural network display");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
