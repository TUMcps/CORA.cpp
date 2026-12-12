// save - saves an agent to a file
//
// One torch archive: the weights of the actor, the critics and their targets as the state of
// their torch modules, the activations, the optimizers' states, the options, the generator's
// state and the count of the updates, and the replay buffer's rows if asked. Only a DdpgAgent and a
// Td3Agent save (load builds one of the two); an agent of another class, a subclass included, is
// Error::not_supported, since it would come back as another class.
//
// Syntax:
//           agent.save(path);
//           agent.save(path, with_buffer);
//
// Inputs:
//           path - the file (any string)
//           with_buffer - whether the buffer's rows are saved; optional, default false
//
// Outputs:
//           -
//
// See also: load, cora/nn/rl/agent.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/agents/agentDDPG.m:saveobj
// CORA: nn/rl/agents/agentTD3.m:saveobj

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/activation.h"
#include "cora/nn/rl/actor.h"
#include "cora/nn/rl/agent.h"
#include "cora/nn/rl/critic.h"
#include "cora/nn/rl/options/actor_options.h"
#include "cora/nn/rl/options/agent_options.h"
#include "cora/nn/rl/options/critic_options.h"
#include "cora/nn/rl/options/set_propagation.h"
#include "cora/nn/rl/options/td3_options.h"
#include "cora/nn/rl/replay_buffer.h"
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
#include <typeinfo>
#include <variant>
#include <vector>

namespace cora::nn::rl {

using torch::serialize::OutputArchive;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void aux_put(OutputArchive &a, const std::string &key, double v) { a.write(key, c10::IValue(v)); }
void aux_put(OutputArchive &a, const std::string &key, int64_t v) { a.write(key, c10::IValue(v)); }
void aux_put(OutputArchive &a, const std::string &key, bool v) { a.write(key, c10::IValue(v)); }
void aux_put(OutputArchive &a, const std::string &key, const std::string &v) {
    a.write(key, c10::IValue(v));
}


// The options -------------------------------------------------------------------------------------

void aux_save_optim(OutputArchive &a, const std::string &k, const OptimizerOptions &o) {
    // the kind and every hyperparameter of either kind
    aux_put(a, k + ".kind", int64_t(o.kind));
    aux_put(a, k + ".lr", o.lr);
    aux_put(a, k + ".momentum", o.momentum);
    aux_put(a, k + ".beta1", o.beta1);
    aux_put(a, k + ".beta2", o.beta2);
    aux_put(a, k + ".epsilon", o.epsilon);
    aux_put(a, k + ".amsgrad", o.amsgrad);
    aux_put(a, k + ".lambda", o.lambda);
}

void aux_save_propagation(OutputArchive &a, const std::string &k, const SetPropagation &p) {
    // the lines, the errors and the backward pass
    aux_put(a, k + ".poly_method", p.poly_method);
    aux_put(a, k + ".num_approx_err", p.num_approx_err);
    aux_put(a, k + ".approx_error_order", p.approx_error_order);
    aux_put(a, k + ".custom_backward", p.custom_backward);
    aux_put(a, k + ".exact_backprop", p.exact_backprop);
}

/// The actor's method: the index of the alternative and its fields.
void aux_save_actor_method(OutputArchive &a, const ActorMethod &method) {
    aux_put(a, "actor.method", int64_t(method.index()));
    // the weights of the set-based actor, or the samples of an attack
    if (const auto *set = std::get_if<SetActor>(&method)) {
        aux_put(a, "actor.eta", set->eta);
        aux_put(a, "actor.omega", set->omega);
        aux_save_propagation(a, "actor.propagation", set->propagation);
    } else if (const auto *attack = std::get_if<AttackActor>(&method)) {
        aux_put(a, "actor.kind", int64_t(attack->kind));
        aux_put(a, "actor.samples", attack->samples);
        aux_put(a, "actor.alpha", attack->alpha);
        aux_put(a, "actor.beta", attack->beta);
    }
}

void aux_save_options(OutputArchive &a, const AgentOptions &o) {
    // the algorithm's numbers and the noise
    aux_put(a, "gamma", o.gamma);
    aux_put(a, "tau", o.tau);
    aux_put(a, "batch_size", o.batch_size);
    aux_put(a, "buffer_size", o.buffer_size);
    aux_put(a, "noise.radius", o.noise.radius);
    aux_put(a, "noise.has_generators", o.noise.generators.defined());
    if (o.noise.generators.defined()) {
        a.write("noise.generators", to_torch(o.noise.generators).cpu());
    }
    // the exploration, the actor's optimizer and method
    aux_put(a, "exploration.type", int64_t(o.exploration.type));
    aux_put(a, "exploration.scale", o.exploration.scale);
    aux_put(a, "exploration.decay", o.exploration.decay);
    aux_save_optim(a, "actor.optim", o.actor.optim);
    aux_save_actor_method(a, o.actor.method);
    aux_save_optim(a, "critic.optim", o.critic.optim);
    // the critic's method: point or set
    const auto *set = std::get_if<SetCritic>(&o.critic.method);
    aux_put(a, "critic.method", int64_t(o.critic.method.index()));
    if (set) {
        aux_put(a, "critic.eta", set->eta);
        aux_save_propagation(a, "critic.propagation", set->propagation);
    }
    // the seed and where the agent runs
    aux_put(a, "seed", static_cast<int64_t>(o.seed));
    aux_put(a, "device", o.device);
    aux_put(a, "threads", int64_t(o.threads));
    aux_put(a, "ramp_episodes", int64_t(o.ramp_episodes));
}


// The networks ------------------------------------------------------------------------------------

/// A network of the agent: its module's parameters (W0, b0, ...), its target's, the activations
/// and the state of its optimizer, as one nested archive.
void aux_save_network(OutputArchive &archive, const std::string &key, NeuralNetworkModule &module,
                      NeuralNetworkModule &target, torch::optim::Optimizer &optimizer) {
    OutputArchive net, tgt, opt;
    module->save(net);
    target->save(tgt);
    optimizer.save(opt);
    std::vector<int64_t> activations;
    const NeuralNetwork nn = module->network();
    for (const Activation f : nn.activations()) {
        // only the activations without parameters of their own: a dense chain of them
        if (f == Activation::softplus || f == Activation::group_sort) {
            CORA_FAIL(Error::not_supported,
                      "Agent::save: activations with parameters (softplus, group_sort) are not "
                      "saved");
        }
        activations.push_back(int64_t(f));
    }
    net.write("activations", torch::tensor(activations, torch::kLong));
    archive.write(key, net);
    archive.write(key + ".target", tgt);
    archive.write(key + ".optimizer", opt);
}


// The steps ---------------------------------------------------------------------------------------

/// The header of the file: the format and its version, the kind of agent and the device.
void aux_save_header(OutputArchive &archive, bool td3, const std::string &device) {
    aux_put(archive, "format", std::string(kFormat));
    aux_put(archive, "version", kVersion);
    aux_put(archive, "kind", std::string(td3 ? "td3" : "ddpg"));
    aux_put(archive, "device", device);
}

/// The options as a nested archive, with TD3's smoothing of the target and its policy delay.
void aux_save_settings(OutputArchive &archive, const AgentOptions &options, const Td3Agent *td3) {
    OutputArchive settings;
    aux_save_options(settings, options);
    if (td3) {
        const Td3Options &t = td3->td3_options();
        aux_put(settings, "target_noise", t.target_noise);
        aux_put(settings, "target_noise_on", int64_t(t.target_noise_on));
        aux_put(settings, "target_clip", t.target_clip);
        aux_put(settings, "policy_delay", t.policy_delay);
    }
    archive.write("options", settings);
}

/// The networks of the actor and the critics, their targets and optimizers.
void aux_save_networks(OutputArchive &archive, Actor &actor,
                       const std::vector<std::unique_ptr<Critic>> &critics) {
    aux_save_network(archive, "actor", actor.module(), actor.target(), actor.optimizer());
    for (std::size_t i = 0; i < critics.size(); ++i) {
        aux_save_network(archive, "critic" + std::to_string(i), critics[i]->module(),
                         critics[i]->target(), critics[i]->optimizer());
    }
}

/// The state of the training: the generator, the updates, the buffer.
void aux_save_state(OutputArchive &archive, const torch::Tensor &generator, int64_t updates,
                    const ReplayBuffer &buffer, bool with_buffer) {
    archive.write("generator", generator);
    aux_put(archive, "updates", updates);
    OutputArchive rows;
    buffer.save(rows, with_buffer);
    archive.write("buffer", rows);
}

/// The Td3Agent that the agent is, or none for a DdpgAgent; any other class is refused (always: the
/// file would load as another class).
const Td3Agent *aux_td3_or_ddpg(const Agent &agent) {
    if (typeid(agent) == typeid(Td3Agent)) {
        return static_cast<const Td3Agent *>(&agent);
    }
    if (typeid(agent) != typeid(DdpgAgent)) {
        CORA_FAIL(Error::not_supported,
                  std::string("Agent::save: only a DdpgAgent and a Td3Agent can be saved, not a ") +
                      typeid(agent).name());
    }
    return nullptr;
}

} // namespace


// ===========================================  MAIN  =========================================== //

void Agent::save(const std::string &path, bool with_buffer) const {
    // check inputs
    InputChecks checks;

    // 1. the archive of the file
    OutputArchive archive;
    // 2. the kind of agent: TD3, or DDPG (another class is refused)
    const Td3Agent *td3 = aux_td3_or_ddpg(*this);
    // 3. the header: the format, the kind and the device
    aux_save_header(archive, td3 != nullptr, tensor_options_.device().str());
    // 4. the options
    aux_save_settings(archive, options_, td3);
    // 5. the networks, their targets and optimizers
    aux_save_networks(archive, *actor_, critics_);
    // 6. the state of the training: the generator, the updates, the buffer
    aux_save_state(archive, generator_.get_state(), updates_, *buffer_, with_buffer);
    // 7. the file
    archive.save_to(path);
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
