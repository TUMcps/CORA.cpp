// test_layer_softplus - the softplus layer: (1 / k) log(1 + exp(k x))
//
// Softplus of sharpness 1 and 2, root and inverse square root on points; sets through them stay
// enclosing, by both lines, in a batch, as gradients and as polynomial zonotopes of order 3.

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/nonlinear/nnSoftPlusLayer.m
// CORA: nn/layers/nonlinear/nnRootLayer.m
// CORA: nn/layers/nonlinear/nnInvSqrtRootLayer.m
// CORA: nn/@neuralNetwork/evaluateZonotopeBatch.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/nonlinear/inv_sqrt_root.h"
#include "cora/nn/layer/nonlinear/root.h"
#include "cora/nn/layer/nonlinear/softplus.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_options.h"
#include "cora/nn/neural_network/options/zonotope_batch_options.h"
#include "cora/nn/neural_network/verify.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>


using namespace cora;
using namespace cora::sets;
using namespace cora::nn;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The points in the interval [c - r, c + r] of the network lie in the zonotope's support in 20
/// directions.
int aux_violations(const NeuralNetwork &nn, const Zonotope &X, const Zonotope &Y, int out) {
    cora::Rng rng(9);
    int violations = 0;
    const std::vector<double> y =
        nn.evaluate(X.rand_point(100, "extreme", rng)).matrix_transpose().data();
    for (int k = 0; k < 10; ++k) {
        const std::vector<double> d = test::random_direction(rng, out);
        const double bound = test::support(Y, d);
        for (int j = 0; j < 100; ++j) {
            double v = 0;
            for (int i = 0; i < out; ++i) {
                v += d[std::size_t(i)] * y[std::size_t(i) * 100 + std::size_t(j)];
            }
            violations += v > bound + 1e-9;
        }
    }
    return violations;
}

/// The network with every layer as a matrix (sets take matrices only).
NeuralNetwork aux_dense(const NeuralNetwork &nn) {
    std::vector<Layer> layers;
    for (const Layer &L : nn.pairs().layers) {
        layers.push_back({L.dense(), L.b});
    }
    return NeuralNetwork(cora::nn::detail::Pairs{}, layers, nn.pairs().activations);
}

void new_activations(const std::string &b) {
    const Tensor x({{0.5, 2.0}});
    // softplus with sharpness 1 and 2 (CORA: (1 / k) log(1 + e^(k x))), root, inverse square root
    check(test::close(NeuralNetwork({Softplus(1.0, 2)}).evaluate(x),
                      {std::log(1 + std::exp(0.5)), std::log(1 + std::exp(2.0))}, 1e-14),
          b + ": softplus");
    const NeuralNetwork sharp({Softplus(2.0, 2)});
    check(sharp.pairs().layers.size() == 2 &&
              test::close(sharp.evaluate(x),
                          {0.5 * std::log(1 + std::exp(1.0)), 0.5 * std::log(1 + std::exp(4.0))},
                          1e-14),
          b + ": softplus of sharpness 2");
    check(test::close(NeuralNetwork({Root(2)}).evaluate(x), {std::sqrt(0.5), std::sqrt(2.0)},
                      1e-14) &&
              test::close(NeuralNetwork({InvSqrtRoot(2)}).evaluate(x),
                          {std::pow(0.5, -0.5), std::pow(2.0, -0.5)}, 1e-14),
          b + ": root and inverse square root");
    check(test::raises([] { Softplus(0.0, 2); }, Error::wrong_input_in_constructor),
          b + ": a sharpness of 0");
    // a set through each layer encloses the points, by both lines, and the batch and gradient
    const Zonotope X(Tensor({1.5, 2.5}), Tensor({{0.5, 0.0}, {0.0, 0.4}}));
    for (const AnyLayer &layer : std::vector<AnyLayer>{Softplus(2.0, 2), Root(2), InvSqrtRoot(2)}) {
        const NeuralNetwork nn({layer});
        for (const PolyMethod m : {PolyMethod::singh, PolyMethod::regression}) {
            check(aux_violations(nn, X, aux_dense(nn).evaluate(X, {.poly_method = m}), 2) == 0,
                  b + ": the set through a layer of activation " +
                      std::to_string(int(nn.pairs().activations[0])));
        }
        const ZonotopeBatch out = nn.evaluate_zonotope_batch(
            Tensor({{1.5, 2.5}}), Tensor::from_data({0.5, 0.0, 0.0, 0.4}, {1, 2, 2}));
        const Zonotope Y(out.c.squeeze(0), out.G.squeeze(0));
        check(aux_violations(nn, X, Y, 2) == 0, b + ": the batch through the layer");
        // the gradient at a point against the Jacobian, and the interval enclosure of the gradient
        const Tensor p({{1.5, 2.5}}), g({{1.0, 1.0}});
        check(test::close(nn.backprop(p, g),
                          aux_dense(nn).sensitivity(Tensor({1.5, 2.5})).sum(0).data(), 1e-12),
              b + ": the gradient is the Jacobian's");
        const auto [lo, hi] = nn.backprop_interval_batch(p, p, g, g);
        check(test::close(lo, nn.backprop(p, g), 1e-12) && test::close(hi, lo, 1e-12),
              b + ": the gradient bounds on a point");
    }
    // verify takes none of them
    check(test::raises([] { NeuralNetwork({Root(2)}).verify(NnProperty{}, 1.0); },
                       Error::not_supported),
          b + ": verify rejects the layers");
    // an order-3 polynomial zonotope takes their derivatives (Taylor), and stays enclosing
    for (const AnyLayer &layer : std::vector<AnyLayer>{Softplus(1.0, 2), Root(2), InvSqrtRoot(2)}) {
        const NeuralNetwork nn({layer});
        const PolyZonotope P(X);
        for (const PolyMethod m : {PolyMethod::taylor, PolyMethod::regression}) {
            const PolyZonotope Y =
                aux_dense(nn).evaluate(P, {.poly_method = m, .orders = {{3, 3}}});
            check(aux_violations(nn, X, Y.zonotope(), 2) == 0,
                  b + ": an order-3 polynomial zonotope through activation " +
                      std::to_string(int(nn.pairs().activations[0])));
        }
    }
    {
        // a valid call without checks
        ChecksScope off(false);
        check(NeuralNetwork({Softplus(2.0, 2)}).pairs().layers.size() == 2,
              b + ": a valid call without checks");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { new_activations(b); });
    return test::finish("Softplus layer");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
