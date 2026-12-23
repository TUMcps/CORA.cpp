// test_lean_nn_activation_layers - the sign, reciprocal and product layers against CORALean
//
// Bit for bit: a network with a Sign or a Reciprocal layer against neuralNetwork.evaluate, and the
// line of a Product layer after a linear layer against nnLayer.productLine.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/neuralNetwork/sign_layer
// ORACLE: coracpp/neuralNetwork/reciprocal_layer
// ORACLE: coracpp/neuralNetwork/product_layer

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/neural_network.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/layer/nonlinear/product.h"
#include "cora/nn/layer/nonlinear/reciprocal.h"
#include "cora/nn/layer/nonlinear/sign.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/sets/zonotope/zonotope.h"
#include "nn/neural_network/private/priv_layers.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::nn;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The network's set and the oracle's of the linear layer (W, b) and the activation, without the
/// zero generators of the oracle's linear layer.
void aux_check(const std::string &label, const NeuralNetwork &nn, const lean::NnLayer &activation,
               const Tensor &W, const Tensor &b, const Zonotope &Z) {
    const std::vector<lean::NnLayer> layers{lean::NnLayer::linear(W, b), activation};
    const lean::Zonotope Y = lean::evaluate_network(layers, lean::Zonotope(Z), "singh");
    const Tensor G = Y.generators().gather();
    // the input's generators, then those of the activation
    const int64_t h = Z.nr_generators(), m = b.shape()[0];
    std::vector<int64_t> keep;
    keep.reserve(std::size_t(h + m));
    for (int64_t j = 0; j < h; ++j) {
        keep.push_back(j);
    }
    for (int64_t j = 0; j < m; ++j) {
        keep.push_back(h + m + j);
    }
    oracle::check(label, nn.evaluate(Z), lean::Zonotope(Y.center().gather(), G.take(keep, -1)));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("neuralNetwork.evaluate") ||
        !oracle::serves("nnLayer.productLine")) {
        return 0;
    }
    oracle::run("neuralNetwork.evaluate", [&](oracle::Random &rnd) {
        for (const int64_t m : {1, 4, 7}) {
            const Tensor W = rnd.matrix(m, 3), b = rnd.point(m);
            const Zonotope Z(rnd.point(3), rnd.matrix(3, 5).matrix_transpose() * 0.4);
            const Linear linear(W, b);
            aux_check("sign", NeuralNetwork({linear, Sign()}), lean::NnLayer::sign(), W, b, Z);
            aux_check("reciprocal", NeuralNetwork({linear, Reciprocal()}),
                      lean::NnLayer::line("reciprocal"), W, b, Z);
        }
    });

    // the product of the two halves of a linear layer's outputs: its line on the zonotope
    oracle::run("nnLayer.productLine", [&](oracle::Random &rnd) {
        for (const int64_t n : {1, 3, 6}) {
            const NeuralNetwork nn({Linear(rnd.matrix(2 * n, 3), rnd.point(2 * n)), Product()});
            const Zonotope Z(rnd.point(3), rnd.matrix(3, 5).matrix_transpose() * 0.4);
            // the zonotope before the product: the linear layer's, exact
            const Layer &L = nn.pairs().layers[0];
            const Tensor c = L.W.matmul(Z.center().expand_dims(-1)).squeeze(-1) + L.b,
                         G = L.W.matmul(Z.generators().matrix_transpose());
            const PrivLine line = priv_product_line(c.reshape({1, 2 * n}),
                                                    G.matrix_transpose().expand_dims(0), Tensor());
            const lean::NnLine ref = lean::product_line(c, G, Tensor());
            oracle::check("product slope", line.slope.reshape({2 * n, 1}), ref.slope);
            oracle::check("product offset", line.offset.slice(-1, 0, n).reshape({n, 1}),
                          ref.offset);
            oracle::check("product radius", line.radius.slice(-1, 0, n).reshape({n, 1}), ref.error);
        }
    });
    return test::finish("lean nn activation layers");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
