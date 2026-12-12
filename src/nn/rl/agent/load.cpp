// load - loads an agent that save wrote
//
// A DdpgAgent or a Td3Agent of the saved networks, options and state on the saved device or on
// `device`: it acts, evaluates and trains on as the saved one did.
//
// Syntax:
//           std::unique_ptr<Agent> a = Agent::load(path);
//           std::unique_ptr<Agent> a = Agent::load(path, device);
//
// Inputs:
//           path - a file of Agent::save (any string)
//           device - where the agent runs (optional):
//             ""                 the saved device (default)
//             "cpu"              the CPU
//             "cuda", "cuda:1"   a GPU
//
// Outputs:
//           a - the agent
//
// See also: save, cora/nn/rl/agent.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/agents/agentDDPG.m:saveobj
// CORA: nn/rl/agents/agentTD3.m:saveobj

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/activation.h"
#include "cora/nn/rl/agent.h"
#include "cora/nn/rl/options/actor_options.h"
#include "cora/nn/rl/options/agent_options.h"
#include "cora/nn/rl/options/critic_options.h"
#include "cora/nn/rl/options/ddpg_options.h"
#include "cora/nn/rl/options/exploration.h"
#include "cora/nn/rl/options/set_propagation.h"
#include "cora/nn/rl/options/td3_options.h"
#include "cora/nn/train/module.h"
#include "cora/nn/train/options/optimizer_options.h"
#include "nn/rl/agent/private/priv_format.h"

#include "cora/global/backend/torch.h"
#include "cora/global/error.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <torch/serialize.h>
#include <vector>

namespace cora::nn::rl {

using torch::serialize::InputArchive;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The entries -------------------------------------------------------------------------------------

/// A scalar of the archive: a number, a flag or a text.
template <typename T>
T aux_get(InputArchive &archive, const std::string &key) {
    c10::IValue value;
    if (!(archive.try_read(key, value))) {
        CORA_FAIL(Error::wrong_value, "Agent::load: the file has no entry '" + key + "'");
    }
    if constexpr (std::is_same_v<T, std::string>) {
        return value.toStringRef();
    } else if constexpr (std::is_same_v<T, bool>) {
        return value.toBool();
    } else if constexpr (std::is_same_v<T, double>) {
        return value.toDouble();
    } else {
        return static_cast<T>(value.toInt());
    }
}

/// A tensor of the archive.
torch::Tensor aux_tensor(InputArchive &archive, const std::string &key) {
    torch::Tensor t;
    if (!(archive.try_read(key, t))) {
        CORA_FAIL(Error::wrong_value, "Agent::load: the file has no tensor '" + key + "'");
    }
    return t;
}


// The options -------------------------------------------------------------------------------------

OptimizerOptions aux_load_optim(InputArchive &a, const std::string &k) {
    OptimizerOptions o;
    // the kind and every hyperparameter of either kind
    o.kind = static_cast<OptimizerOptions::Kind>(aux_get<int64_t>(a, k + ".kind"));
    o.lr = aux_get<double>(a, k + ".lr");
    o.momentum = aux_get<double>(a, k + ".momentum");
    o.beta1 = aux_get<double>(a, k + ".beta1");
    o.beta2 = aux_get<double>(a, k + ".beta2");
    o.epsilon = aux_get<double>(a, k + ".epsilon");
    o.amsgrad = aux_get<bool>(a, k + ".amsgrad");
    o.lambda = aux_get<double>(a, k + ".lambda");
    return o;
}

SetPropagation aux_load_propagation(InputArchive &a, const std::string &k) {
    SetPropagation p;
    // the lines, the errors and the backward pass
    p.poly_method = aux_get<std::string>(a, k + ".poly_method");
    p.num_approx_err = aux_get<double>(a, k + ".num_approx_err");
    p.approx_error_order = aux_get<std::string>(a, k + ".approx_error_order");
    p.custom_backward = aux_get<bool>(a, k + ".custom_backward");
    p.exact_backprop = aux_get<bool>(a, k + ".exact_backprop");
    return p;
}

ActorMethod aux_load_actor_method(InputArchive &a) {
    const int64_t index = aux_get<int64_t>(a, "actor.method");
    if (index == 1) {
        SetActor set;
        set.eta = aux_get<double>(a, "actor.eta");
        set.omega = aux_get<double>(a, "actor.omega");
        set.propagation = aux_load_propagation(a, "actor.propagation");
        return set;
    }
    // the adversarial baselines
    if (index == 2) {
        AttackActor attack;
        attack.kind = static_cast<AttackActor::Kind>(aux_get<int64_t>(a, "actor.kind"));
        attack.samples = aux_get<int64_t>(a, "actor.samples");
        attack.alpha = aux_get<double>(a, "actor.alpha");
        attack.beta = aux_get<double>(a, "actor.beta");
        return attack;
    }
    return PointActor{};
}

void aux_load_options(InputArchive &a, AgentOptions &o) {
    // the algorithm's numbers and the noise
    o.gamma = aux_get<double>(a, "gamma");
    o.tau = aux_get<double>(a, "tau");
    o.batch_size = aux_get<int64_t>(a, "batch_size");
    o.buffer_size = aux_get<int64_t>(a, "buffer_size");
    o.noise.radius = aux_get<double>(a, "noise.radius");
    if (aux_get<bool>(a, "noise.has_generators")) {
        o.noise.generators = from_torch(aux_tensor(a, "noise.generators").cpu());
    }
    // the exploration, the actor's optimizer and method
    o.exploration.type = static_cast<Exploration::Type>(aux_get<int64_t>(a, "exploration.type"));
    o.exploration.scale = aux_get<double>(a, "exploration.scale");
    o.exploration.decay = aux_get<double>(a, "exploration.decay");
    o.actor.optim = aux_load_optim(a, "actor.optim");
    o.actor.method = aux_load_actor_method(a);
    o.critic.optim = aux_load_optim(a, "critic.optim");
    // the critic's method: point or set
    if (aux_get<int64_t>(a, "critic.method") == 1) {
        SetCritic set;
        set.eta = aux_get<double>(a, "critic.eta");
        set.propagation = aux_load_propagation(a, "critic.propagation");
        o.critic.method = set;
    } else {
        o.critic.method = PointCritic{};
    }
    // the seed and where the agent runs
    o.seed = static_cast<uint64_t>(aux_get<int64_t>(a, "seed"));
    o.device = aux_get<std::string>(a, "device");
    o.threads = static_cast<int>(aux_get<int64_t>(a, "threads"));
    o.ramp_episodes = static_cast<int>(aux_get<int64_t>(a, "ramp_episodes"));
}


// The networks ------------------------------------------------------------------------------------

/// The network of a nested archive (its parameters on the archive's device).
NeuralNetwork aux_load_network(InputArchive &archive, const std::string &key) {
    InputArchive net;
    if (!(archive.try_read(key, net))) {
        CORA_FAIL(Error::wrong_value, "Agent::load: the file has no network '" + key + "'");
    }
    const torch::Tensor codes = aux_tensor(net, "activations").cpu();
    std::vector<Activation> activations;
    std::vector<NeuralNetwork::Layer> layers;
    for (int64_t k = 0; k < codes.numel(); ++k) {
        activations.push_back(static_cast<Activation>(codes[k].item<int64_t>()));
        // the parameters W<k> and b<k> of the module
        const std::string index = std::to_string(k);
        std::string w_key = "W", b_key = "b";
        w_key += index;
        b_key += index;
        layers.push_back(NeuralNetwork::Layer::linear(from_torch(aux_tensor(net, w_key)),
                                                      from_torch(aux_tensor(net, b_key))));
    }
    return NeuralNetwork(layers, activations);
}

/// The target and the optimizer of a network that was built from the archive's parameters.
void aux_load_state(InputArchive &archive, const std::string &key, NeuralNetworkModule &target,
                    torch::optim::Optimizer &optimizer) {
    InputArchive tgt, opt;
    archive.read(key + ".target", tgt);
    archive.read(key + ".optimizer", opt);
    target->load(tgt);
    optimizer.load(opt);
}


// The steps ---------------------------------------------------------------------------------------

/// The archive of a file of Agent::save, read on the CPU; raises if it is no such file.
InputArchive aux_open(const std::string &path) {
    InputArchive archive;
    try {
        archive.load_from(path, torch::Device(torch::kCPU));
    } catch (const c10::Error &) {
        CORA_FAIL(Error::wrong_value, "Agent::load: '" + path + "' is not a file of Agent::save");
    }
    if (!(aux_get<std::string>(archive, "format") == kFormat &&
          aux_get<int64_t>(archive, "version") == kVersion)) {
        CORA_FAIL(Error::wrong_value, "Agent::load: '" + path + "' is not an agent of version " +
                                          std::to_string(kVersion));
    }
    return archive;
}

/// The agent of the saved options and networks: TD3 with its smoothing, or DDPG.
std::unique_ptr<Agent> aux_build_agent(InputArchive &archive, const std::string &device) {
    InputArchive settings;
    archive.read("options", settings);
    Td3Options o;
    aux_load_options(settings, o);
    if (!device.empty()) {
        o.device = device;
    }
    // the agent of the saved networks
    const NeuralNetwork actor_nn = aux_load_network(archive, "actor");
    if (aux_get<std::string>(archive, "kind") == "td3") {
        o.target_noise = aux_get<double>(settings, "target_noise");
        o.target_noise_on = static_cast<TargetNoise>(aux_get<int64_t>(settings, "target_noise_on"));
        o.target_clip = aux_get<double>(settings, "target_clip");
        o.policy_delay = aux_get<int64_t>(settings, "policy_delay");
        return std::make_unique<Td3Agent>(actor_nn, aux_load_network(archive, "critic0"),
                                          aux_load_network(archive, "critic1"), o);
    }
    DdpgOptions ddpg;
    static_cast<AgentOptions &>(ddpg) = o;
    return std::make_unique<DdpgAgent>(actor_nn, aux_load_network(archive, "critic0"), ddpg);
}

/// The targets and optimizers of the networks, the generator and the buffer of the saved agent.
void aux_load_training(Agent &agent, InputArchive &archive) {
    aux_load_state(archive, "actor", agent.actor().target(), agent.actor().optimizer());
    for (std::size_t i = 0; i < agent.num_critics(); ++i) {
        aux_load_state(archive, "critic" + std::to_string(i), agent.critic(i).target(),
                       agent.critic(i).optimizer());
    }
    agent.generator().set_state(aux_tensor(archive, "generator").cpu());
    InputArchive rows;
    archive.read("buffer", rows);
    agent.buffer().load(rows);
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::unique_ptr<Agent> Agent::load(const std::string &path, const std::string &device) {
    // check inputs
    InputChecks checks;

    // 1. the archive of the file, read on the CPU
    InputArchive archive = aux_open(path);
    // 2. the device: the one asked for, else the saved one
    const torch::Device on =
        torch_device(device.empty() ? aux_get<std::string>(archive, "device") : device);
    // 3. the archive on that device
    if (!on.is_cpu()) {
        archive.load_from(path, on);
    }
    // 4. the agent of the saved options and networks
    std::unique_ptr<Agent> agent = aux_build_agent(archive, device);
    // 5. the targets, the optimizers, the generator and the buffer
    aux_load_training(*agent, archive);
    // 6. the updates so far
    agent->updates_ = aux_get<int64_t>(archive, "updates");
    // 7. the agent
    return agent;
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
