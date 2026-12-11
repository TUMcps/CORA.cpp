// test_agent_load_torch - loading an agent
//
// A loaded TD3 agent is a TD3 agent with the saved options and buffer; a file that save did not
// write is refused.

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
#include "cora/nn/rl/agent.h"
#include "cora/nn/rl/options/agent_options.h"
#include "cora/nn/rl/options/td3_options.h"
#include "cora/nn/rl/replay_buffer.h"
#include "nn/rl/rl_testing.h"
#include "testing.h"

#include <filesystem>
#include <fstream>
#include <memory>

using namespace cora;
using namespace cora::nn;
using namespace cora::nn::rl;
using test::check;
using test::raises;


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    Td3Options o;
    static_cast<AgentOptions &>(o) = rl_test::small_options();
    o.policy_delay = 3;
    Td3Agent agent(rl_test::small_actor(2, 1), rl_test::small_critic(3),
                   rl_test::small_critic(3, 5), o);
    const ReplayTransition t = rl_test::transitions(6, 2, 1);
    agent.observe(t.state, t.action, t.reward, t.next_state, t.terminated);
    const std::filesystem::path dir = std::filesystem::temp_directory_path();
    const std::string path = (dir / "cora_test_agent_load.pt").string();
    agent.save(path, true);
    const std::unique_ptr<Agent> loaded = Agent::load(path);
    const auto *td3 = dynamic_cast<const Td3Agent *>(loaded.get());
    // TD3 with its options and buffer
    check(td3 && td3->td3_options().policy_delay == 3 && loaded->buffer().size() == 6,
          "a TD3 agent with its options and buffer");
    const std::string junk = (dir / "cora_test_agent_load.txt").string();
    std::ofstream(junk) << "not an agent";
    check(raises([&] { Agent::load(junk); }, Error::wrong_value),
          "a file of another kind is refused");
    {
        ChecksScope off(false);
        check(Agent::load(path)->num_critics() == 2, "a load with the checks off");
    }
    std::filesystem::remove(path);
    std::filesystem::remove(junk);
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
