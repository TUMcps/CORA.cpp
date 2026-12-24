// test_neural_network_evaluate_points - a network at points, and the derivatives
//
// Random chains and graphs against a recomputation entry by entry, derivatives against finite
// differences.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   24-December-2026
// Reviewed:      ---

// PROPERTY: coracpp/neuralNetwork/evaluate_points
// PROPERTY: coracpp/neuralNetwork/activation_slopes
// PROPERTY: coracpp/neuralNetwork/elementary_activations

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "nn/neural_network/private/priv_layers.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

const std::vector<Activation> kActivations{
    Activation::identity,   Activation::relu,     Activation::sigmoid, Activation::tanh,
    Activation::square,     Activation::sign,     Activation::floor,   Activation::cube,
    Activation::inverse,    Activation::sin,      Activation::cos,     Activation::exp,
    Activation::reciprocal, Activation::softplus, Activation::root,    Activation::inv_sqrt_root};

/// The activation of one number.
double aux_value(Activation a, double x) {
    switch (a) {
    case Activation::relu:
        return std::max(x, 0.0);
    case Activation::sigmoid:
        return 1.0 / (1.0 + std::exp(-x));
    case Activation::tanh:
        return std::tanh(x);
    case Activation::square:
        return x * x;
    case Activation::sign:
        return x > 0 ? 1.0 : x < 0 ? -1.0 : 0.0;
    case Activation::floor:
        return std::floor(x);
    case Activation::cube:
        return x * x * x;
    case Activation::inverse:
        return 1.0 / x;
    // the periodic ones and the parts of a softmax
    case Activation::sin:
        return std::sin(x);
    case Activation::cos:
        return std::cos(x);
    case Activation::exp:
        return std::exp(x);
    case Activation::reciprocal:
        return 1.0 / std::max(x, 1.0);
    case Activation::softplus:
        return std::log(1.0 + std::exp(x));
    case Activation::root:
        return std::sqrt(x);
    case Activation::inv_sqrt_root:
        return std::pow(x, -0.5);
    default:
        return x;
    }
}

/// A random matrix.
Tensor aux_random(Rng &rng, int64_t rows, int64_t cols, double scale) {
    return Tensor::from_data(rng.uniform(std::size_t(rows * cols), -scale, scale), {rows, cols});
}

/// W x + b of one point, entry by entry.
std::vector<double> aux_affine(const Tensor &W, const Tensor &b, const std::vector<double> &x) {
    const std::vector<double> w = W.data();
    std::vector<double> y = b.data();
    for (std::size_t i = 0; i < y.size(); ++i) {
        for (std::size_t j = 0; j < x.size(); ++j) {
            y[i] += w[i * x.size() + j] * x[j];
        }
    }
    return y;
}

/// Random networks of two layers and an output layer, as a chain and with a residual from the
/// input, at random points; a positive bias keeps the domain of inverse and the roots.
void points_of_random_networks(const std::string &b) {
    Rng rng(7);
    for (const Activation a : kActivations) {
        const bool positive =
            a == Activation::inverse || a == Activation::root || a == Activation::inv_sqrt_root;
        const double shift = positive ? 8.0 : 0.0;
        std::vector<Layer> layers{
            {aux_random(rng, 3, 3, 0.5), aux_random(rng, 3, 1, 0.5).reshape({3}) + shift},
            {aux_random(rng, 3, 3, 0.1), aux_random(rng, 3, 1, 0.5).reshape({3}) + shift},
            {aux_random(rng, 2, 3, 0.5), aux_random(rng, 2, 1, 0.5).reshape({2})}};
        const std::vector<Activation> acts{a, a, Activation::identity};
        // the chain, then the graph
        for (const bool graph : {false, true}) {
            std::vector<Layer> L = layers;
            if (graph) {
                // the second layer also reads the input through a small map
                L[1].residuals.push_back(
                    {-1, std::make_shared<const Layer>(
                             Layer{aux_random(rng, 3, 3, 0.1), Tensor::zeros({3})})});
            }
            const NeuralNetwork nn(cora::nn::detail::Pairs{}, L, acts);
            const Tensor x = aux_random(rng, 4, 3, 0.5);
            const std::vector<double> y = nn.evaluate(x).data(), px = x.data();
            // every point through the layers by hand
            bool same = true;
            for (std::size_t n = 0; n < 4; ++n) {
                std::vector<double> in(px.begin() + 3 * n, px.begin() + 3 * n + 3), h = in;
                for (std::size_t k = 0; k < L.size(); ++k) {
                    h = aux_affine(L[k].W, L[k].b, h);
                    for (const Residual &r : L[k].residuals) {
                        const std::vector<double> z = aux_affine(r.map->W, r.map->b, in);
                        for (std::size_t i = 0; i < h.size(); ++i) {
                            h[i] += z[i];
                        }
                    }
                    for (double &v : h) {
                        v = aux_value(acts[k], v);
                    }
                }
                for (std::size_t i = 0; i < h.size(); ++i) {
                    same =
                        same && test::close(y[n * h.size() + i], h[i], 1e-9 * (1 + std::abs(h[i])));
                }
            }
            check(same, b + ": " + (graph ? "graph" : "chain") + " of activation " +
                            std::to_string(int(a)));
        }
    }
}

/// The derivatives against central differences at random points away from the kinks, and the two
/// products with a slope as transposes of one another.
void derivatives_of_random_points(const std::string &b) {
    Rng rng(11);
    for (const Activation a : kActivations) {
        // positive points, away from the integers
        std::vector<double> x = rng.uniform(64, 0.3, 2.0);
        for (double &v : x) {
            // floor and sign jump at integers, reciprocal has a kink at 1
            if (std::abs(v - std::round(v)) < 1e-2) {
                v += 0.05;
            }
        }
        const Tensor t = Tensor::from_data(x, {8, 8});
        const double h = 1e-6;
        const std::vector<double> d = priv_derivative(a, t).data(), p = priv_apply(a, t + h).data(),
                                  m = priv_apply(a, t - h).data();
        bool same = true;
        for (std::size_t i = 0; i < d.size(); ++i) {
            const double fd = (p[i] - m[i]) / (2 * h);
            same = same && std::abs(fd - d[i]) <= 1e-5 * (1 + std::abs(d[i]));
        }
        check(same, b + ": derivative of activation " + std::to_string(int(a)));
    }
    // <slope_times(m, x), g> = <x, slope_times_t(m, g)>, neuron by neuron and for a product
    for (const Activation a : {Activation::relu, Activation::product}) {
        const Tensor m = aux_random(rng, 2, 6, 1.0), x = aux_random(rng, 2, 6, 1.0),
                     g = aux_random(rng, 2, 6, 1.0);
        const std::vector<double> l = priv_slope_times(a, m, x).multiply(g).data(),
                                  r = x.multiply(priv_slope_times_t(a, m, g)).data();
        double sl = 0.0, sr = 0.0;
        for (std::size_t i = 0; i < l.size(); ++i) {
            sl += l[i], sr += r[i];
        }
        check(test::close(sl, sr, 1e-12), b + ": the slope and its transpose");
    }
}

/// Points of the wrong width are refused; the checks off, the same values.
void wrong_points_are_refused(const std::string &b) {
    const NeuralNetwork nn(cora::nn::detail::Pairs{}, {{Tensor::eye(2), Tensor::zeros({2})}},
                           {Activation::relu});
    check(test::raises([&] { nn.evaluate(Tensor::zeros({3, 3})); }, Error::dimension_mismatch),
          b + ": points of the wrong width");
    const Tensor x = Tensor::from_data({-1.0, 2.0}, {1, 2}), on = nn.evaluate(x);
    ChecksScope off(false);
    check(test::close(nn.evaluate(x), on, 0), b + ": the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        points_of_random_networks(b);
        derivatives_of_random_points(b);
        wrong_points_are_refused(b);
    });
    return test::finish("neural_network evaluate points");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
