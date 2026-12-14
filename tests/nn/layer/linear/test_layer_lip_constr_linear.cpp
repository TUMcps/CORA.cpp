// test_layer_lip_constr_linear - the Lipschitz constrained linear layer: rows scaled to lambda
//
// A row of absolute sum above lambda is scaled down, the others stay; the counts of neurons and
// parameters of a network.

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/linear/nnLipConstrLinearLayer.m
// CORA: nn/@neuralNetwork/getNumNeurons.m
// CORA: nn/@neuralNetwork/getNumParams.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/batch_norm.h"
#include "cora/nn/layer/linear/identity.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/layer/linear/lip_constr_linear.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/neural_network/neural_network.h"
#include "testing.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The layer's map of the rows x, with its bias.
Tensor aux_apply(const Layer &layer, const Tensor &x) { return layer.rows(x) + layer.b; }

void lipschitz_and_counts(const std::string &b) {
    const Tensor W({{3.0, -1.0}, {0.25, 0.25}}), bias({4.0, 1.0});
    const Layer lip = LipConstrLinear(W, bias, 2.0);
    // row 0 has the absolute sum 4 > 2: scaled by 1/2; row 1 stays
    check(test::close(aux_apply(lip, Tensor({{1.0, 1.0}})), std::vector<double>{3.0, 1.5}),
          b + ": rows of absolute sum above lambda are scaled down");
    check(test::raises([&] { LipConstrLinear(W, bias, 0.0); }, Error::wrong_input_in_constructor),
          b + ": lambda must be positive");
    const NeuralNetwork nn({Linear(W, bias), ReLU(), Linear(Tensor({{1.0, 2.0}}), Tensor({0.0}))});
    check(nn.num_neurons() == std::vector<int64_t>({2, 2, 1}), b + ": numbers of neurons");
    check(nn.num_params() == 4 + 2 + 2 + 1, b + ": number of parameters");
    const NeuralNetwork sparse({Identity(2)});
    check(test::raises([&] { sparse.num_params(); }, Error::not_supported),
          b + ": parameters of a gather layer");
    {
        ChecksScope off(false);
        check(BatchNorm(Tensor({1.0}), Tensor({0.0}), Tensor({0.0}), Tensor({1.0}), {1, 1, 1})
                      .outputs() == 1,
              b + ": a valid call without checks");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { lipschitz_and_counts(b); });
    return test::finish("LipConstrLinear layer");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
