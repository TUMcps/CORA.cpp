// test_crown_bounds_property - CROWN's bounds of the activation inputs hold the sampled inputs
//
// Random networks (fixed seeds, ReLU, sigmoid and tanh hidden layers, 2 to 4 inputs) over a random
// interval of inputs: priv_crown_bounds, with 0 and with a few slope steps of alpha-CROWN, bounds
// the input z_k of every activation layer from below and above for 2000 sampled points of the
// interval, so the bounds hold the true inputs; each bound lies within the zonotope's own (it is
// intersected with them), and a bound never has its lower end above its upper end.

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: coracpp/neuralNetwork/crown_bounds
// PROPERTY: coracpp/neuralNetwork/zono_bounds_line

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "nn/neural_network/private/priv_zono_batch.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A random network of the sizes with the activation after each hidden layer.
NeuralNetwork aux_network(Rng &rng, const std::vector<int64_t> &sizes, Activation hidden) {
    std::vector<Layer> layers;
    std::vector<Activation> acts;
    // the weights scaled by the width, the biases of 0.3
    for (std::size_t k = 0; k + 1 < sizes.size(); ++k) {
        std::vector<double> W(static_cast<std::size_t>(sizes[k + 1] * sizes[k])),
            b(static_cast<std::size_t>(sizes[k + 1]));
        rng.normal(W.data(), W.size(), 1.0 / std::sqrt(double(sizes[k])));
        rng.normal(b.data(), b.size(), 0.3);
        layers.push_back(
            {Tensor::from_data(W, {sizes[k + 1], sizes[k]}), Tensor::from_data(b, {sizes[k + 1]})});
        acts.push_back(k + 2 < sizes.size() ? hidden : Activation::identity);
    }
    return {cora::nn::detail::Pairs{}, layers, acts};
}

/// The activation of a tensor.
Tensor aux_activation(Activation a, const Tensor &z) {
    if (a == Activation::relu) {
        return z.maximum(0.0);
    }
    return a == Activation::sigmoid ? z.sigmoid() : z.tanh();
}

void bounds_hold_the_sampled_inputs() {
    Rng rng(97);
    int checked = 0;
    for (const Activation act : {Activation::relu, Activation::sigmoid, Activation::tanh}) {
        for (const std::vector<int64_t> &sizes :
             {std::vector<int64_t>{2, 5, 5, 2}, std::vector<int64_t>{3, 6, 4, 6, 2},
              std::vector<int64_t>{4, 8, 2}}) {
            // a network, an interval of inputs and the zonotope of its propagation
            const NeuralNetwork nn = aux_network(rng, sizes, act);
            const int64_t n = sizes.front();
            std::vector<double> xv(static_cast<size_t>(n)), rv(static_cast<size_t>(n));
            rng.uniform(xv.data(), xv.size(), -0.5, 0.5);
            rng.uniform(rv.data(), rv.size(), 0.05, 0.4);
            const Tensor x = Tensor::from_data(xv, {1, n}), r = Tensor::from_data(rv, {1, n});
            const ZonoNet net(nn, 4, 2, "bounds", "length");
            const ZonoInput in = net.input_zonotope(x, r);
            const ZonoPropagation out =
                net.forward(in.c, in.dr, in.G, x.zeros_like({1, 0}), nullptr, true);
            // the inputs of the activation layers at 2000 points of the interval
            std::vector<double> pts(static_cast<size_t>(2000 * n));
            rng.uniform(pts.data(), pts.size(), -1.0, 1.0);
            const size_t hidden = sizes.size() - 2;
            std::vector<Tensor> zs;
            Tensor h = Tensor::from_data(pts, {2000, n}).multiply(r) + x;
            for (size_t k = 0; k < hidden; ++k) {
                zs.push_back(net.map(k, h) + net.b[k]);
                h = aux_activation(act, zs.back());
            }
            // the bounds by CROWN and by alpha-CROWN against the sampled inputs
            for (const int64_t steps : {0, 5}) {
                const ZonoBounds crown =
                    priv_crown_bounds(out, net, x, r, steps, 0.25, int64_t(1) << 30);
                check(crown.l.size() >= hidden && crown.u.size() >= hidden,
                      "crown bounds: a bound for every activation layer");
                for (size_t k = 0; k < hidden && k < crown.l.size(); ++k) {
                    const bool holds = zs[k].greater_equal(crown.l[k] - 1e-9).min().item() > 0 &&
                                       zs[k].less_equal(crown.u[k] + 1e-9).min().item() > 0;
                    check(holds, "crown bounds: the sampled inputs of activation layer " +
                                     std::to_string(k) + " are within the bounds");
                    check(crown.l[k].less_equal(crown.u[k] + 1e-12).min().item() > 0,
                          "crown bounds: the lower end is not above the upper");
                    // intersected with the zonotope's own
                    const bool within = (crown.l[k] - out.layers[k].l).min().item() >= -1e-9 &&
                                        (out.layers[k].u - crown.u[k]).min().item() >= -1e-9;
                    check(within, "crown bounds: within those of the zonotope");
                    ++checked;
                }
            }
        }
    }
    check(checked > 20, "crown bounds: layers checked");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    bounds_hold_the_sampled_inputs();
    return test::finish("crown bounds property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
