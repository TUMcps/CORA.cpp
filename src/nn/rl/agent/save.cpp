// save - saves an agent to a file
//
// One torch archive: the weights of the actor, the critics and their targets as the state of
// their torch modules, the activations, the optimizers' states, the options, the generator's
// state and the count of the updates, and the replay buffer's rows if asked.
//
// Syntax:
//           agent.save(path);
//           agent.save(path, with_buffer);
//
// Inputs:
//           path - the file
//           with_buffer - whether the buffer's rows are saved
//
// Outputs:
//           (none) - the file
//
// See also: load, cora/nn/rl/agent.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   01-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/agents/agentDDPG.m:saveobj
// CORA: nn/rl/agents/agentTD3.m:saveobj

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/agent.h"
#include "nn/rl/agent/private/priv_format.h"

#include "cora/global/backend/torch.h"
#include "cora/global/error.h"

#include <torch/serialize.h>

namespace cora {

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
    if (o.noise.generators.defined())
        a.write("noise.generators", to_torch(o.noise.generators).cpu());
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
        if (f == Activation::softplus || f == Activation::group_sort)
            CORA_FAIL(Error::not_supported,
                      "Agent::save: activations with parameters (softplus, group_sort) are not "
                      "saved");
        activations.push_back(int64_t(f));
    }
    net.write("activations", torch::tensor(activations, torch::kLong));
    archive.write(key, net);
    archive.write(key + ".target", tgt);
    archive.write(key + ".optimizer", opt);
}

} // namespace


// ===========================================  MAIN  =========================================== //

void Agent::save(const std::string &path, bool with_buffer) const {
    // check inputs
    InputChecks checks;

    OutputArchive archive;
    aux_put(archive, "format", std::string(kFormat));
    aux_put(archive, "version", kVersion);
    const auto *td3 = dynamic_cast<const Td3Agent *>(this);
    aux_put(archive, "kind", std::string(td3 ? "td3" : "ddpg"));
    aux_put(archive, "device", tensor_options_.device().str());
    OutputArchive settings;
    aux_save_options(settings, options_);
    if (td3) {
        // TD3's smoothing of the target and its policy delay
        const Td3Options &t = td3->td3_options();
        aux_put(settings, "target_noise", t.target_noise);
        aux_put(settings, "target_noise_on", int64_t(t.target_noise_on));
        aux_put(settings, "target_clip", t.target_clip);
        aux_put(settings, "policy_delay", t.policy_delay);
    }
    archive.write("options", settings);
    // the networks, their targets and optimizers
    aux_save_network(archive, "actor", actor_->module(), actor_->target(), actor_->optimizer());
    for (std::size_t i = 0; i < critics_.size(); ++i)
        aux_save_network(archive, "critic" + std::to_string(i), critics_[i]->module(),
                         critics_[i]->target(), critics_[i]->optimizer());
    // the state of the training: the generator, the updates, the buffer
    archive.write("generator", generator_.get_state());
    aux_put(archive, "updates", updates_);
    OutputArchive rows;
    buffer_->save(rows, with_buffer);
    archive.write("buffer", rows);
    archive.save_to(path);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
