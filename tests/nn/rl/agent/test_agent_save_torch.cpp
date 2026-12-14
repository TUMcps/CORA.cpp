// test_agent_save_torch - saving an agent
//
// A saved agent is loaded with the same actions; a network whose activations have parameters is
// not saved.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/agents/agentDDPG.m:saveobj
// CORA: nn/rl/agents/agentTD3.m:saveobj

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/nonlinear/softplus.h"
#include "cora/nn/layer/nonlinear/tanh.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/rl/agent.h"
#include "nn/rl/rl_testing.h"
#include "testing.h"

#include <filesystem>

using namespace cora;
using namespace cora::nn;
using namespace cora::nn::rl;
using test::check;
using test::raises;


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    DdpgAgent agent(rl_test::small_actor(2, 1), rl_test::small_critic(3), rl_test::small_options());

    const std::string path =
        (std::filesystem::temp_directory_path() / "cora_test_agent_save.pt").string();
    agent.save(path);
    torch::manual_seed(4);
    const torch::Tensor x = torch::rand({3, 2}, rl_test::cpu64());
    // the loaded agent acts the same
    check(torch::equal(Agent::load(path)->act(x), agent.act(x)), "the loaded agent acts the same");
    const NeuralNetwork soft =
        rl_test::random_network({2, 4, 1}, {Softplus(), Tanh()}, 2, rl_test::cpu64());
    DdpgAgent with_softplus(soft, rl_test::small_critic(3), rl_test::small_options());
    check(raises([&] { with_softplus.save(path); }, Error::not_supported),
          "activations with parameters are not saved");
    {
        ChecksScope off(false);
        agent.save(path, true);
        check(Agent::load(path)->num_critics() == 1, "a save with the checks off");
    }
    std::filesystem::remove(path);
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
