// test_losses_cast_network_torch - an agent's network on its dtype and device
//
// A float32 network cast to float64 computes the same to float32's rounding; a network that is
// no dense chain is refused, also as the actor of an agent.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA.cpp only: cast_network has no CORA original (CORA's networks are MATLAB arrays)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/backend/torch.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/gather.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/layer/nonlinear/tanh.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/rl/agent.h"
#include "cora/nn/rl/losses.h"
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
    const NeuralNetwork single = rl_test::random_network(
        {2, 4, 1}, {ReLU(), Tanh()}, 2, torch::TensorOptions().dtype(torch::kFloat32));
    const NeuralNetwork cast = cast_network(single, rl_test::cpu64());
    torch::manual_seed(4);
    const torch::Tensor x = torch::rand({4, 2}, rl_test::cpu64());
    const torch::Tensor a = to_torch(cast.evaluate(from_torch(x)));
    const torch::Tensor b = to_torch(single.evaluate(from_torch(x.to(torch::kFloat32))));
    // the same map in another dtype
    check(a.scalar_type() == torch::kFloat64 &&
              torch::allclose(a, b.to(torch::kFloat64), 1e-5, 1e-6),
          "the same map in float64");
    const NeuralNetwork gather(
        {Gather({1, 0}, 2, from_torch(torch::zeros({2}, rl_test::cpu64())))});
    check(raises([&] { cast_network(gather, rl_test::cpu64()); }, Error::not_supported),
          "a network that is no dense chain is refused");
    // the actor of an agent, whose first layer gives the agent its dtype and device
    const NeuralNetwork actor({Gather({1, 0}, 2, from_torch(torch::zeros({2}, rl_test::cpu64()))),
                               ReLU(),
                               Linear(from_torch(torch::ones({1, 2}, rl_test::cpu64())),
                                      from_torch(torch::zeros({1}, rl_test::cpu64())))});
    check(raises([&] { DdpgAgent(actor, rl_test::small_critic(3), rl_test::small_options()); },
                 Error::not_supported),
          "an actor that is no dense chain is refused");
    {
        ChecksScope off(false);
        check(cast_network(single, rl_test::cpu64()).pairs().layers.size() == 2,
              "a cast with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
