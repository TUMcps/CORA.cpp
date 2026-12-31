// test_neural_network_tensor_elements - networks with convolutions on sets of tensors

// Authors:       Claude Sonnet 5.6
// Written:       31-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA's sets hold column vectors.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/linear/conv2d.h"
#include "cora/nn/layer/linear/conv_transpose2d.h"
#include "cora/nn/layer/linear/gather.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Numbers in [-1, 1] of the shape.
Tensor random_of(cora::Rng &rng, const Shape &shape) {
    std::vector<double> v(std::size_t(shape.numel()));
    rng.uniform(v.data(), v.size(), -1.0, 1.0);
    return Tensor::from_data(v, shape);
}

/// A convolution, a transposed one back to the image, a gather and a matrix, with ReLUs.
NeuralNetwork network(cora::Rng &rng) {
    const Conv2d down(random_of(rng, {2, 1, 2, 2}), random_of(rng, {18}), {1, 4, 4});
    const ConvTranspose2d up(random_of(rng, {2, 1, 2, 2}), random_of(rng, {16}), {1, 4, 4});
    const Gather pick({15, 0, 5, 10, 3, 6}, 16, random_of(rng, {6}));
    return NeuralNetwork(
        {down, ReLU(), up, ReLU(), pick, Linear(random_of(rng, {3, 6}), random_of(rng, {3}))});
}

/// The outputs of sampled points lie in the sets of the three classes.
void outputs_lie_in_the_set(const std::string &b) {
    cora::Rng rng(7);
    const NeuralNetwork nn = network(rng);
    const Shape shape{1, 4, 4};
    const Zonotope X =
        Zonotope::tensor(random_of(rng, shape), random_of(rng, {5, 1, 4, 4}) * 0.2, shape);
    const Tensor x = X.rand_point(50, "standard", rng);
    const Tensor y = nn.evaluate(x);
    const Zonotope Y = nn.evaluate(X);
    check(Y.contains(y, "exact", 1e-7).all(), b + ": zonotope");
    const Zonotope P(nn.evaluate(X.poly_zonotope()));
    check(P.contains(y, "exact", 1e-7).all(), b + ": polynomial zonotope");
    const ConZonotope C = nn.evaluate_con_zonotope(ConZonotope(X));
    check(C.contains(y, "exact", 1e-7).all(), b + ": constrained zonotope");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { outputs_lie_in_the_set(b); });
    return test::finish("neural_network tensor elements");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
