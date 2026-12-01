// priv_agent_io - saving an agent to a file and loading it to train on or to evaluate
//
// See cora/nn/rl/agent.h. The file is one torch archive (torch::save's format): the weights of the
// actor, the critics and their targets as the state of their torch modules, the activations, the
// optimizers' states, the options, the generators' states and the count of the updates, and the
// replay buffer if asked. A loaded agent acts, evaluates and trains on as the saved one did.
//
// Syntax:
//           agent.save("agent.pt");   std::unique_ptr<Agent> a = Agent::load("agent.pt");
//
// See also: cora/nn/rl/agent.h, cora/nn/train/module.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/agents/agentDDPG.m:saveobj
// CORA: nn/rl/agents/agentTD3.m:saveobj

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/agent.h"

#include "cora/global/backend/torch.h"
#include "cora/global/error.h"

#include <torch/serialize.h>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using torch::serialize::InputArchive;
using torch::serialize::OutputArchive;

// The entries -------------------------------------------------------------------------------------

/// The name and the version of the format: a file of another version is refused.
constexpr const char *kFormat = "cora.rl.agent";
constexpr int64_t kVersion = 1;

/// A scalar of the archive: a number, a flag or a text.
template <typename T>
T aux_get(InputArchive &archive, const std::string &key) {
    c10::IValue value;
    if (!(archive.try_read(key, value)))
        CORA_FAIL(Error::wrong_value, "Agent::load: the file has no entry '" + key + "'");
    if constexpr (std::is_same_v<T, std::string>)
        return value.toStringRef();
    else if constexpr (std::is_same_v<T, bool>)
        return value.toBool();
    else if constexpr (std::is_same_v<T, double>)
        return value.toDouble();
    else
        return static_cast<T>(value.toInt());
}

/// A tensor of the archive.
torch::Tensor aux_tensor(InputArchive &archive, const std::string &key) {
    torch::Tensor t;
    if (!(archive.try_read(key, t)))
        CORA_FAIL(Error::wrong_value, "Agent::load: the file has no tensor '" + key + "'");
    return t;
}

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

void aux_save_propagation(OutputArchive &a, const std::string &k, const SetPropagation &p) {
    // the lines, the errors and the backward pass
    aux_put(a, k + ".poly_method", p.poly_method);
    aux_put(a, k + ".num_approx_err", p.num_approx_err);
    aux_put(a, k + ".approx_error_order", p.approx_error_order);
    aux_put(a, k + ".custom_backward", p.custom_backward);
    aux_put(a, k + ".exact_backprop", p.exact_backprop);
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

void aux_load_options(InputArchive &a, AgentOptions &o) {
    // the algorithm's numbers and the noise
    o.gamma = aux_get<double>(a, "gamma");
    o.tau = aux_get<double>(a, "tau");
    o.batch_size = aux_get<int64_t>(a, "batch_size");
    o.buffer_size = aux_get<int64_t>(a, "buffer_size");
    o.noise.radius = aux_get<double>(a, "noise.radius");
    if (aux_get<bool>(a, "noise.has_generators"))
        o.noise.generators = from_torch(aux_tensor(a, "noise.generators").cpu());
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

/// The network of a nested archive (its parameters on the archive's device).
NeuralNetwork aux_load_network(InputArchive &archive, const std::string &key) {
    InputArchive net;
    if (!(archive.try_read(key, net)))
        CORA_FAIL(Error::wrong_value, "Agent::load: the file has no network '" + key + "'");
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

} // namespace


// ===========================================  MAIN  =========================================== //

// Saving ------------------------------------------------------------------------------------------

void Agent::save(const std::string &path, bool with_buffer) const {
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

// Loading -----------------------------------------------------------------------------------------

std::unique_ptr<Agent> Agent::load(const std::string &path, const std::string &device) {
    // the device: the one asked for, else the saved one (read from the file mapped to the CPU)
    InputArchive archive;
    try {
        archive.load_from(path, torch::Device(torch::kCPU));
    } catch (const c10::Error &) {
        CORA_FAIL(Error::wrong_value, "Agent::load: '" + path + "' is not a file of Agent::save");
    }
    if (!(aux_get<std::string>(archive, "format") == kFormat &&
          aux_get<int64_t>(archive, "version") == kVersion))
        CORA_FAIL(Error::wrong_value, "Agent::load: '" + path + "' is not an agent of version " +
                                          std::to_string(kVersion));
    const torch::Device on =
        torch_device(device.empty() ? aux_get<std::string>(archive, "device") : device);
    if (!on.is_cpu()) archive.load_from(path, on);
    InputArchive settings;
    archive.read("options", settings);
    Td3Options o;
    aux_load_options(settings, o);
    if (!device.empty()) o.device = device;
    // the agent of the saved networks
    const NeuralNetwork actor_nn = aux_load_network(archive, "actor");
    std::unique_ptr<Agent> agent;
    if (aux_get<std::string>(archive, "kind") == "td3") {
        o.target_noise = aux_get<double>(settings, "target_noise");
        o.target_noise_on = static_cast<TargetNoise>(aux_get<int64_t>(settings, "target_noise_on"));
        o.target_clip = aux_get<double>(settings, "target_clip");
        o.policy_delay = aux_get<int64_t>(settings, "policy_delay");
        agent = std::make_unique<Td3Agent>(actor_nn, aux_load_network(archive, "critic0"),
                                           aux_load_network(archive, "critic1"), o);
    } else {
        DdpgOptions ddpg;
        static_cast<AgentOptions &>(ddpg) = o;
        agent = std::make_unique<DdpgAgent>(actor_nn, aux_load_network(archive, "critic0"), ddpg);
    }
    // the targets, the optimizers and the state of the training
    aux_load_state(archive, "actor", agent->actor_->target(), agent->actor_->optimizer());
    for (std::size_t i = 0; i < agent->critics_.size(); ++i)
        aux_load_state(archive, "critic" + std::to_string(i), agent->critics_[i]->target(),
                       agent->critics_[i]->optimizer());
    agent->generator_.set_state(aux_tensor(archive, "generator").cpu());
    agent->updates_ = aux_get<int64_t>(archive, "updates");
    InputArchive rows;
    archive.read("buffer", rows);
    agent->buffer_->load(rows);
    return agent;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
