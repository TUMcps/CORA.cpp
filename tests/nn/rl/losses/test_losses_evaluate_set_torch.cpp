// test_losses_evaluate_set_torch - the output sets of a network over zonotopes
//
// The output set of a batch of zonotopes holds the network's outputs at points of the input
// sets; centers of another size are refused.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: evaluate_set has no CORA original (CORA calls evaluateZonotopeBatch in place)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/backend/torch.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/rl/losses.h"
#include "cora/nn/rl/options/set_propagation.h"
#include "nn/rl/rl_testing.h"
#include "testing.h"

using namespace cora;
using namespace cora::nn;
using namespace cora::nn::rl;
using test::check;
using test::raises;


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    const NeuralNetwork net = rl_test::small_actor(2, 1);
    torch::manual_seed(4);
    const torch::Tensor c = torch::rand({3, 2}, rl_test::cpu64());
    const torch::Tensor G = 0.1 * torch::rand({3, 2, 2}, rl_test::cpu64());
    const SetValue Y = evaluate_set(net, c, G, SetPropagation{});
    // points of the input sets map into the output sets
    const torch::Tensor beta = 2.0 * torch::rand({3, 1, 2}, rl_test::cpu64()) - 1.0;
    const torch::Tensor x = c + beta.matmul(G).squeeze(1);
    const torch::Tensor y = to_torch(net.evaluate(from_torch(x)));
    check(((y - Y.c).abs() <= Y.G.abs().sum(1) + 1e-9).all().item<bool>(),
          "the output sets hold the outputs of points of the input sets");
    check(
        raises(
            [&] { evaluate_set(net, torch::rand({3, 3}, rl_test::cpu64()), G, SetPropagation{}); },
            Error::dimension_mismatch),
        "centers of another size are refused");
    {
        ChecksScope off(false);
        check(evaluate_set(net, c, G, SetPropagation{}).c.size(0) == 3,
              "the sets with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
