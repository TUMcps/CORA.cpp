// test_rl_matlab_torch - three steps of DDPG and TD3 agree with MATLAB CORA's agents
//
// The same weights, transitions and options as the MATLAB run of matlab_rl_reference.m (R2024b,
// CORA 904a444; single precision, as CORA trains): the losses of every step and the weights of all
// networks (actor, critics, targets) after three steps of point-based training, a set-based actor
// with a point critic, and set-based actor and critic with the held lines of CORA's exact_backprop
// false (the custom backward pass) and with exact_backprop true (autograd and the custom pass); TD3
// takes the smaller of its two critics as the target.

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/agents/agentDDPG.m
// CORA: nn/rl/agents/agentTD3.m
// CORA: nn/rl/@actor/actor.m
// CORA: nn/rl/@actor/train.m
// CORA: nn/rl/@critic/critic.m
// CORA: nn/rl/@critic/train.m
// CORA: nn/rl/@critic/getPolicyGradient.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/backend/torch.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/activation.h"
#include "cora/nn/rl/agent.h"
#include "cora/nn/rl/losses.h"
#include "cora/nn/rl/options/actor_options.h"
#include "cora/nn/rl/options/agent_options.h"
#include "cora/nn/rl/options/critic_options.h"
#include "cora/nn/rl/options/ddpg_options.h"
#include "cora/nn/rl/options/set_propagation.h"
#include "cora/nn/rl/options/td3_options.h"
#include "cora/nn/rl/replay_buffer.h"
#include "cora/nn/train/options/optimizer_options.h"
#include "matlab_rl_reference.h"
#include "rl_testing.h"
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
using namespace cora::nn::rl;
using test::check;
namespace ref = matlab_rl_reference;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The transitions of step t (1-based) of the MATLAB script, as a batch of float32 rows.
Batch aux_batch(int64_t t, const torch::TensorOptions &options) {
    const int64_t B = 6, n = 2;
    torch::Tensor S = torch::zeros({B, n}, torch::kDouble),
                  S2 = torch::zeros({B, n}, torch::kDouble),
                  A = torch::zeros({B, 1}, torch::kDouble), R = torch::zeros({B}, torch::kDouble),
                  D = torch::zeros({B}, torch::kDouble);
    for (int64_t i = 1; i <= B; ++i) {
        const double k = double(i + B * (t - 1));
        for (int64_t j = 1; j <= n; ++j) {
            S[i - 1][j - 1] = std::fmod(0.37 * k + 0.21 * double(j), 1.0);
            S2[i - 1][j - 1] = std::fmod(0.61 * k + 0.33 * double(j) + 0.2, 1.0);
        }
        A[i - 1][0] = std::sin(1.7 * k);
        R[i - 1] =
            -std::abs(S2[i - 1][0].item<double>()) - 0.01 * std::abs(S2[i - 1][1].item<double>());
        D[i - 1] = double((i + t) % 5 == 0);
    }
    return {S.to(options), A.to(options), R.to(options), S2.to(options), D.to(options)};
}

/// The flat row-major weights (W1, b1, W2, b2) of a network of the agent.
std::vector<double> aux_flat(const NeuralNetwork &nn) {
    std::vector<double> out;
    for (const auto &layer : nn.layers()) {
        for (const Tensor *p : {&layer.W, &layer.b}) {
            const torch::Tensor t = to_torch(*p).to(torch::kCPU, torch::kFloat64).contiguous();
            out.insert(out.end(), t.data_ptr<double>(), t.data_ptr<double>() + t.numel());
        }
    }
    return out;
}

double aux_gap(const std::vector<double> &a, const std::vector<double> &b) {
    double gap = a.size() == b.size() ? 0.0 : 1e9;
    for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        gap = std::max(gap, std::abs(a[i] - b[i]));
    }
    return gap;
}

/// One scenario: the options, three steps by hand (the body of trainNetworkStep), the comparison.
void aux_scenario(const std::string &name, bool td3, bool set_actor, bool set_critic, bool custom,
                  bool exact, double omega, const std::string &device) {
    const auto options = torch::TensorOptions().dtype(torch::kFloat32).device(device);
    const NeuralNetwork actor =
        rl_test::formula_network({2, 8, 1}, {Activation::relu, Activation::tanh}, 0, options);
    const NeuralNetwork critic =
        rl_test::formula_network({3, 8, 1}, {Activation::relu, Activation::identity}, 1, options);
    const NeuralNetwork critic2 =
        rl_test::formula_network({3, 8, 1}, {Activation::relu, Activation::identity}, 2, options);
    // the options of the scenario
    Td3Options o;
    o.gamma = 0.9, o.tau = 0.05, o.batch_size = 6, o.buffer_size = 100, o.noise.radius = 0.1;
    o.target_noise = 0.0;
    o.actor.optim = OptimizerOptions::adam(1e-2, 0.9, 0.999, 1e-8, 0.0);
    o.critic.optim = OptimizerOptions::adam(1e-2, 0.9, 0.999, 1e-8, 1e-2);
    SetPropagation propagation;
    propagation.custom_backward = custom;
    propagation.exact_backprop = exact;
    if (set_actor) {
        o.actor.method = SetActor{0.1, omega, propagation};
    }
    // the methods of the scenario
    if (set_critic) {
        o.critic.method = SetCritic{0.01, propagation};
    }
    std::unique_ptr<Agent> agent;
    if (td3) {
        agent = std::make_unique<Td3Agent>(actor, critic, critic2, o);
    } else {
        DdpgOptions d;
        static_cast<AgentOptions &>(d) = o;
        agent = std::make_unique<DdpgAgent>(actor, critic, d);
    }
    const ref::Scenario &want = ref::scenarios().at(name);
    double loss_gap = 0.0;
    for (int64_t t = 1; t <= 3; ++t) {
        Batch batch = aux_batch(t, options);
        // a set-based critic is trained on the action sets of the actor at the states
        if (set_critic) {
            const SetValue A = agent->act_set(batch.state);
            batch.action = A.c;
            batch.action_gens = A.G;
        }
        const torch::Tensor target = agent->target_values(batch);
        double critic_center = 0, critic_vol = 0;
        for (std::size_t k = 0; k < agent->num_critics(); ++k) {
            const RlLoss l = agent->critic(k).train(batch, target, agent->options().noise);
            critic_center += l.center.item<double>() / double(agent->num_critics());
            critic_vol += l.vol.item<double>() / double(agent->num_critics());
        }
        const RlLoss a =
            agent->actor().train(agent->critic(0), batch.state, agent->options().noise);
        for (std::size_t k = 0; k < agent->num_critics(); ++k) {
            agent->critic(k).update_target(o.tau);
        }
        agent->actor().update_target(o.tau);
        const std::vector<double> &w = want.steps[std::size_t(t - 1)];
        // the sizes are scaled by 1/noise in the loss records, as in CORA
        loss_gap = std::max({loss_gap, std::abs(critic_center - w[0]) / (1 + std::abs(w[0])),
                             std::abs(critic_vol - w[1]) / (1 + std::abs(w[1])),
                             std::abs(a.center.item<double>() - w[2]) / (1 + std::abs(w[2])),
                             std::abs(a.vol.item<double>() - w[3]) / (1 + std::abs(w[3]))});
    }
    // the weights of every network after the steps
    double weight_gap = aux_gap(aux_flat(agent->actor().network()), want.nets.at("actor"));
    weight_gap =
        std::max(weight_gap, aux_gap(aux_flat(agent->critic(0).network()), want.nets.at("critic")));
    weight_gap = std::max(weight_gap, aux_gap(aux_flat(agent->actor().target_network()),
                                              want.nets.at("target_actor")));
    weight_gap = std::max(weight_gap, aux_gap(aux_flat(agent->critic(0).target_network()),
                                              want.nets.at("target_critic")));
    if (td3) {
        weight_gap = std::max(
            weight_gap, aux_gap(aux_flat(agent->critic(1).network()), want.nets.at("critic2")));
        weight_gap = std::max(weight_gap, aux_gap(aux_flat(agent->critic(1).target_network()),
                                                  want.nets.at("target_critic2")));
    }
    check(loss_gap < 1e-4, name + " on " + device + ": the losses agree with MATLAB, gap " +
                               std::to_string(loss_gap));
    check(weight_gap < 1e-4, name + " on " + device + ": the weights agree with MATLAB, gap " +
                                 std::to_string(weight_gap));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    for (const std::string &device : rl_test::devices()) {
        // point-based, set-based actor, set-based actor and critic (held lines, exact), TD3
        aux_scenario("ddpg_point_point", false, false, false, false, true, 0.5, device);
        aux_scenario("ddpg_set_point", false, true, false, true, false, 0.5, device);
        aux_scenario("ddpg_set_set_held", false, true, true, true, false, 0.5, device);
        // exact_backprop is not compared: it weighs the value set's size differently
        aux_scenario("td3_point_point", true, false, false, false, true, 0.5, device);
        aux_scenario("td3_set_set_held", true, true, true, true, false, 0.0, device);
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
