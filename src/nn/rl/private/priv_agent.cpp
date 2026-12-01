// priv_agent - the steps, the update and the loop of an agent
//
// Acting, storing, one update, the targets of DDPG and TD3, and the loop over episodes.
//
// An update draws a batch, computes the targets with the target networks without a graph, trains
// the critics on them, then the actor against the first critic, and lets the targets follow:
// CORA's trainNetworkStep of agentDDPG and agentTD3.
//
// Syntax:
//           DdpgAgent agent(actor_nn, critic_nn, options);   RlHistory h = agent.train(env, o);
//
// See also: cora/nn/rl/agent.h
//
// References:
//    [1] T. Lillicrap et al. "Continuous control with deep reinforcement learning", ICLR 2016.
//    [2] S. Fujimoto, H. van Hoof, D. Meger. "Addressing function approximation error in
//        actor-critic methods", ICML 2018.

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/agents/@agentRL/agentRL.m
// CORA: nn/rl/agents/@agentRL/train.m
// CORA: nn/rl/agents/agentDDPG.m
// CORA: nn/rl/agents/agentTD3.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/agent.h"

#include "cora/global/backend/torch.h"
#include "cora/global/error.h"

#include <ATen/Parallel.h>

#include <chrono>
#include <cmath>
#include <cstdio>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The dtype and device of the agent: the options' device, the network's dtype.
torch::TensorOptions aux_tensor_options(const AgentOptions &options, const NeuralNetwork &actor) {
    // the network's own dtype and device unless the options say
    const Tensor &W = actor.layers().front().W;
    // NOLINTNEXTLINE(backend): the agent lives on libtorch, a network of another backend is moved
    const bool on_torch = is_torch(W);
    const torch::Tensor w = on_torch ? to_torch(W) : torch::Tensor();
    const torch::Device home = on_torch ? w.device() : torch::Device(torch::kCPU);
    const torch::Device device = options.device.empty() ? home : torch_device(options.device);
    return torch::TensorOptions()
        .dtype(on_torch ? w.scalar_type() : torch::kFloat64)
        .device(device);
}

/// Normal values of a shape from the seeded CPU generator, on the device of `options`.
torch::Tensor aux_randn(c10::IntArrayRef shape, torch::Generator &generator,
                        const torch::TensorOptions &options) {
    return torch::randn(shape, generator, torch::TensorOptions().dtype(torch::kFloat64))
        .to(options);
}


/// CORA's aux_updateExplorationFactor: exponential decay in (0, 1], linear below 0.
double aux_exploration_factor(double factor, double decay) {
    return decay > 0 ? factor * decay : std::max(0.0, factor + decay);
}

/// Whether the last early_stop + 1 returns of the history vary by less than 1% of their mean
/// (CORA's rule, with MATLAB's sample standard deviation).
bool aux_stalled(const std::vector<double> &reward, double early_stop) {
    const double window = early_stop + 1.0;
    if (std::isinf(early_stop) || double(reward.size()) <= early_stop + 1.0) return false;
    const std::size_t count = std::size_t(window);
    double mean = 0.0, sum = 0.0;
    for (std::size_t i = reward.size() - count; i < reward.size(); ++i) mean += reward[i];
    mean /= double(count);
    for (std::size_t i = reward.size() - count; i < reward.size(); ++i)
        sum += (reward[i] - mean) * (reward[i] - mean);
    return std::sqrt(sum / double(count - 1)) < std::abs(0.01 * mean);
}

/// A row of CORA's table of the learning: the episode, the time, the losses, return and Q0.
void aux_print_row(std::ostream &log, int64_t episode, double seconds, const RlHistory &h) {
    char line[160];
    std::snprintf(line, sizeof line, "%8lld %9.1fs %12.4g %12.4g %12.4g %12.4g\n",
                  static_cast<long long>(episode), seconds, h.actor_center.back(),
                  h.critic_center.back(), h.reward.back(), h.q0.back());
    log << line;
}

/// The intra-op threads of the CPU while an update or a loop runs: the tensors are small, so the
/// thread pool costs more than it gains (0 leaves torch's own setting).
class ThreadScope {
  public:
    explicit ThreadScope(int threads) : before_(at::get_num_threads()) {
        if (threads > 0 && threads != before_) at::set_num_threads(threads);
    }
    ~ThreadScope() { at::set_num_threads(before_); }
    ThreadScope(const ThreadScope &) = delete;
    ThreadScope &operator=(const ThreadScope &) = delete;

  private:
    int before_;
};

} // namespace


// ===========================================  MAIN  =========================================== //

// The agent ---------------------------------------------------------------------------------------

Agent::Agent(const AgentOptions &options, const NeuralNetwork &actor,
             const std::vector<NeuralNetwork> &critics)
    : options_(options), tensor_options_(aux_tensor_options(options, actor)),
      generator_(torch::make_generator<torch::CPUGeneratorImpl>(options.seed)) {
    options_.validate();
    const int64_t n = actor.input_dim(), m = actor.output_dim();
    for (const NeuralNetwork &c : critics)
        if (!(c.input_dim() == n + m && c.output_dim() == 1))
            CORA_FAIL(Error::dimension_mismatch, "Agent: a critic maps the state and the action (" +
                                                     std::to_string(n + m) +
                                                     " inputs) to a value (1 output)");
    actor_ = std::make_unique<Actor>(actor, options_.actor, tensor_options_);
    for (const NeuralNetwork &c : critics)
        critics_.push_back(std::make_unique<Critic>(c, options_.critic, tensor_options_));
    // a set-based critic stores the generators of the action sets
    const bool set_critic = std::holds_alternative<SetCritic>(options_.critic.method);
    const int64_t gens = set_critic ? actor_->action_generators(options_.noise) : 0;
    buffer_ = std::make_unique<ReplayBuffer>(options_.buffer_size, n, m, gens, tensor_options_,
                                             options_.seed + 1);
}

Agent::~Agent() = default;

torch::Tensor Agent::act(const torch::Tensor &observation) const {
    // the observation on the agent's device
    return actor_->act(observation.to(tensor_options_));
}

SetValue Agent::act_set(const torch::Tensor &observation) const {
    const auto *set = std::get_if<SetActor>(&options_.actor.method);
    if (!(set))
        CORA_FAIL(Error::wrong_field_value,
                  std::string("Agent::act_set: the actor is not set-based"));
    torch::NoGradGuard no_grad;
    const torch::Tensor x = observation.to(tensor_options_);
    return evaluate_set(actor_->network(), x,
                        noise_generators(options_.noise, x.size(1), x.size(0), tensor_options_),
                        set->propagation);
}

torch::Tensor Agent::explore(const torch::Tensor &observation, const torch::Tensor &noise,
                             double factor) {
    torch::NoGradGuard no_grad;
    torch::Tensor x = observation.to(tensor_options_);
    // an adversarial actor acts on the attacked observation (of the first critic's target)
    if (const auto *attack = std::get_if<AttackActor>(&options_.actor.method))
        x = attack_observation(*attack, options_.noise, x, actor_->network(),
                               critics_.front()->target_network(), generator_);
    torch::Tensor a = actor_->act(x) + factor * noise.to(tensor_options_);
    return actor_->bounded() ? a.clamp(-1.0, 1.0) : a;
}

void Agent::observe(const torch::Tensor &state, const torch::Tensor &action,
                    const torch::Tensor &reward, const torch::Tensor &next_state,
                    const torch::Tensor &terminated) {
    ReplayTransition t{state.to(tensor_options_), action.to(tensor_options_),
                       reward.to(tensor_options_), next_state.to(tensor_options_),
                       terminated.to(tensor_options_)};
    // CORA stores the actor's set (its center, not the action executed with the noise)
    if (std::holds_alternative<SetCritic>(options_.critic.method)) {
        const SetValue A = act_set(t.state);
        t.action = A.c;
        t.action_gens = A.G;
    }
    buffer_->add(t);
}

bool Agent::ready() const { return buffer_->size() >= options_.batch_size; }

// The exploration noise ---------------------------------------------------------------------------

torch::Tensor Agent::next_exploration(const torch::Tensor &previous) {
    const Exploration &e = options_.exploration;
    const torch::Tensor w = aux_randn(previous.sizes(), generator_, tensor_options_);
    if (e.type == Exploration::Type::gaussian) return w * e.scale;
    // CORA's Ornstein-Uhlenbeck: theta 0.15, step 0.01
    return previous - 0.15 * previous * 0.01 + e.scale * std::sqrt(0.01) * w;
}

// The update --------------------------------------------------------------------------------------

UpdateResult Agent::update() {
    if (!(ready()))
        CORA_FAIL(Error::wrong_value, "Agent::update: the buffer holds fewer than batch_size = " +
                                          std::to_string(options_.batch_size) + " transitions");
    const ThreadScope threads(options_.threads);
    const Batch batch = buffer_->sample(options_.batch_size);
    const torch::Tensor target = target_values(batch);
    // the critics on the same targets; the loss recorded is their mean
    UpdateResult out;
    out.critic_center = torch::zeros({}, tensor_options_);
    out.critic_vol = torch::zeros({}, tensor_options_);
    for (auto &critic : critics_) {
        const RlLoss l = critic->train(batch, target, options_.noise);
        out.critic_center = out.critic_center + l.center.detach() / double(critics_.size());
        out.critic_vol = out.critic_vol + l.vol.detach() / double(critics_.size());
    }
    ++updates_;
    out.actor_center = torch::zeros({}, tensor_options_);
    out.actor_vol = torch::zeros({}, tensor_options_);
    if (update_actor()) {
        const RlLoss l = actor_->train(*critics_.front(), batch.state, options_.noise);
        out.actor_center = l.center.detach();
        out.actor_vol = l.vol.detach();
        out.actor_updated = true;
        // the targets follow the networks
        for (auto &critic : critics_) critic->update_target(options_.tau);
        actor_->update_target(options_.tau);
    }
    return out;
}

// DDPG --------------------------------------------------------------------------------------------

DdpgAgent::DdpgAgent(const NeuralNetwork &actor, const NeuralNetwork &critic,
                     const DdpgOptions &options)
    : Agent(options, actor, {critic}) {}

torch::Tensor DdpgAgent::target_values(const Batch &batch) {
    torch::NoGradGuard no_grad;
    // the target critic at the target actor's action in the next state
    const torch::Tensor a = actor_->act_target(batch.next_state);
    const torch::Tensor q = critics_[0]->value_target(batch.next_state, a);
    return td_target(batch.reward, batch.terminated, q, options_.gamma);
}

// TD3

Td3Agent::Td3Agent(const NeuralNetwork &actor, const NeuralNetwork &critic1,
                   const NeuralNetwork &critic2, const Td3Options &options)
    : Agent(options, actor, {critic1, critic2}), td3_(options) {
    td3_.validate();
}

bool Td3Agent::update_actor() const { return updates_ % td3_.policy_delay == 0; }

torch::Tensor Td3Agent::target_values(const Batch &batch) {
    torch::NoGradGuard no_grad;
    torch::Tensor s = batch.next_state;
    if (td3_.target_noise_on == TargetNoise::observation) {
        // CORA: the smoothing noise is added to the next observation of the batch
        s = s + aux_randn(s.sizes(), generator_, tensor_options_) * td3_.target_noise;
    }
    torch::Tensor a = actor_->act_target(s);
    if (td3_.target_noise_on == TargetNoise::action) {
        // Fujimoto: clipped noise on the action
        const torch::Tensor w = aux_randn(a.sizes(), generator_, tensor_options_);
        a = (a + (w * td3_.target_noise).clamp(-td3_.target_clip, td3_.target_clip))
                .clamp(-1.0, 1.0);
    }
    // the smaller of the two critics
    const torch::Tensor q =
        torch::min(critics_[0]->value_target(s, a), critics_[1]->value_target(s, a));
    return td_target(batch.reward, batch.terminated, q, options_.gamma);
}

// The loop ----------------------------------------------------------------------------------------

RlHistory Agent::train(Environment &env, const RlTrainOptions &options, std::ostream *log) {
    options.validate();
    const ThreadScope threads(options_.threads);
    const int64_t N = env.num_envs(), n = actor_->network().input_dim(),
                  m = actor_->network().output_dim();
    if (!(env.observation_dim() == n && env.action_dim() == m))
        CORA_FAIL(Error::dimension_mismatch,
                  "Agent::train: the environment has " + std::to_string(env.observation_dim()) +
                      " observations and " + std::to_string(env.action_dim()) +
                      " actions, the actor " + std::to_string(n) + " and " + std::to_string(m));
    // the clock of the log
    const auto started = std::chrono::steady_clock::now();
    const auto elapsed = [&] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    };
    buffer_->reset();
    RlHistory history;
    double factor = 1.0;
    if (log) *log << "   Epoch      Time   Actor loss  Critic loss       Reward           Q0\n";
    for (int64_t episode = 1; episode <= options.episodes; ++episode) {
        // the ramp of the weights of the sizes of the sets
        const double ramp =
            options_.ramp_episodes > 0
                ? std::min(1.0, double(episode - 1) / double(options_.ramp_episodes))
                : 1.0;
        actor_->set_weight_scale(ramp);
        for (auto &critic : critics_) critic->set_weight_scale(ramp);
        // one episode: reset, then act, store and update until all are done
        torch::Tensor obs = env.reset().to(tensor_options_);
        factor = aux_exploration_factor(factor, options_.exploration.decay);
        torch::Tensor e = torch::zeros({N, m}, tensor_options_);
        torch::Tensor active = torch::ones(
            {N}, torch::TensorOptions().dtype(torch::kBool).device(tensor_options_.device()));
        torch::Tensor returns = torch::zeros({N}, tensor_options_);
        torch::Tensor sums = torch::zeros({4}, tensor_options_);
        int64_t updates = 0, actor_updates = 0;
        double q0 = 0.0;
        bool first = true;
        while (active.any().item<bool>()) {
            e = next_exploration(e);
            const torch::Tensor action = explore(obs, e, factor);
            const StepResult step = env.step(action);
            const torch::Tensor next = step.observation.to(tensor_options_);
            const torch::Tensor reward = step.reward.to(tensor_options_);
            const torch::Tensor terminated = step.terminated.to(tensor_options_);
            const torch::Tensor done =
                (step.terminated | step.truncated).to(active.device()).to(torch::kBool);
            // the transitions of the environments that were running
            const torch::Tensor rows = active.nonzero().squeeze(1);
            observe(obs.index_select(0, rows), action.index_select(0, rows),
                    reward.index_select(0, rows), next.index_select(0, rows),
                    terminated.index_select(0, rows));
            if (first) {
                // CORA's Q0: the critic's value of the first action, before any update of it
                q0 = critic(0).value(obs, action).mean().item<double>();
                first = false;
            }
            returns = returns + reward * active.to(tensor_options_.dtype());
            active = active & ~done;
            if (options.vis_rate > 0 && episode % options.vis_rate == 0)
                buffer_->store_visual(next.slice(0, 0, 1), episode);
            obs = next;
            if (ready()) {
                const UpdateResult u = update();
                sums = sums +
                       torch::stack({u.critic_center, u.critic_vol, u.actor_center, u.actor_vol});
                ++updates;
                actor_updates += u.actor_updated ? 1 : 0;
            }
        }
        // the means over the updates of the episode (CORA's aux_normalizeLossHistory)
        const torch::Tensor host = sums.to(torch::kCPU, torch::kFloat64);
        const double *mean = host.data_ptr<double>();
        const double per = double(std::max<int64_t>(updates, 1));
        const double per_actor = double(std::max<int64_t>(actor_updates, 1));
        history.critic_center.push_back(mean[0] / per);
        history.critic_vol.push_back(mean[1] / per);
        history.actor_center.push_back(mean[2] / per_actor);
        history.actor_vol.push_back(mean[3] / per_actor);
        history.reward.push_back(returns.mean().item<double>());
        // the value of the start state
        history.q0.push_back(q0);
        if (log && episode % options.print_freq == 0)
            aux_print_row(*log, episode, elapsed(), history);
        if (aux_stalled(history.reward, options.early_stop)) {
            history.stopped_early = true;
            if (log) *log << "Stopped early: the return of the last episodes did not change.\n";
            break;
        }
    }
    history.train_time = elapsed();
    // the weights are back to their full size
    actor_->set_weight_scale(1.0);
    for (auto &critic : critics_) critic->set_weight_scale(1.0);
    return history;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
