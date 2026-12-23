// test_neural_network_evaluate_factors - polynomial zonotopes whose layers add or track factors
//
// Networks whose errors are new factors, or whose layers have order 2: the outputs of sampled
// points lie in the result.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: coracpp/neuralNetwork/evaluate_factors

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_options.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

Tensor aux_random(Rng &rng, int64_t rows, int64_t cols, double scale) {
    return Tensor::from_data(rng.uniform(std::size_t(rows * cols), -scale, scale), {rows, cols});
}

/// Random networks of two layers on a set with a squared factor and independent generators: each
/// option keeps N(x) of every sampled x inside the interval of the outputs, and the pairs keep x.
void outputs_of_samples_are_inside(const std::string &b) {
    Rng rng(13);
    const Exponents E{{1, 0}, {0, 2}, {1, 1}};
    for (const Activation a : {Activation::relu, Activation::sigmoid, Activation::tanh}) {
        for (const int variant : {0, 1, 2}) {
            const std::vector<Layer> layers{
                {aux_random(rng, 3, 2, 1.0), aux_random(rng, 3, 1, 0.5).reshape({3})},
                {aux_random(rng, 2, 3, 1.0), aux_random(rng, 2, 1, 0.5).reshape({2})}};
            const NeuralNetwork nn(cora::nn::detail::Pairs{}, layers, {a, a});
            const PolyZonotope X(aux_random(rng, 2, 1, 0.5).reshape({2}),
                                 aux_random(rng, 3, 2, 0.3), aux_random(rng, 2, 2, 0.1), E, {1, 2});
            NnOptions options;
            // new factors; order 2 with independent errors; order 2 with new factors and a limit
            options.add_approx_error_to_gi = variant == 1;
            if (variant > 0) {
                options.poly_method = PolyMethod::regression;
                options.orders = {{2, 1, 2}, {2}};
            }
            if (variant == 2) {
                options.num_generators = 6;
            }
            const PolyZonotope Y = nn.evaluate(X, options), XY = nn.evaluate_with_input(X, options);
            const Interval I = Y.interval(), J = XY.interval();
            const std::vector<double> lo = I.infimum().data(), hi = I.sup().data();
            const Tensor x = X.rand_point(200, rng), y = nn.evaluate(x);
            const std::vector<double> v = y.data(), p = x.data();
            bool inside = true;
            for (std::size_t n = 0; n < 200; ++n) {
                for (std::size_t i = 0; i < 2; ++i) {
                    inside = inside && v[2 * n + i] >= lo[i] - 1e-9 && v[2 * n + i] <= hi[i] + 1e-9;
                    inside = inside && p[2 * n + i] >= J.infimum().data()[i] - 1e-9 &&
                             p[2 * n + i] <= J.sup().data()[i] + 1e-9;
                }
            }
            check(inside, b + ": activation " + std::to_string(int(a)) + ", variant " +
                              std::to_string(variant));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(outputs_of_samples_are_inside);
    return test::finish("neural_network evaluate factors");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
