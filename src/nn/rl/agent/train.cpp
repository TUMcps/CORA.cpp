// train - trains the agent in an environment
//
// CORA's train: episodes of the environment, each a reset, then act with exploration, store and
// update after every step once the buffer has a batch, until all environments are done; per
// episode the mean losses, the return and the value of the first action are recorded, and the
// training stops early once the returns stall.
//
// Syntax:
//           RlHistory h = agent.train(env);
//           RlHistory h = agent.train(env, options);
//           RlHistory h = agent.train(env, options, log);
//
// Inputs:
//           env - an Environment of the agent's sizes
//           options - RlTrainOptions
//           log - where the table of the learning goes (nullptr: nowhere)
//
// Outputs:
//           h - the history of the training
//
// See also: update, explore, observe, cora/nn/rl/agent.h
//
// References:
//    [1] T. Lillicrap et al. "Continuous control with deep reinforcement learning", ICLR 2016.
//    [2] S. Fujimoto, H. van Hoof, D. Meger. "Addressing function approximation error in
//        actor-critic methods", ICML 2018.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   01-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/agents/@agentRL/train.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/agent.h"
#include "nn/rl/agent/private/priv_thread_scope.h"

#include "cora/global/error.h"

#include <chrono>
#include <cmath>
#include <cstdio>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The exploration and the early stop --------------------------------------------------------------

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


// The log -----------------------------------------------------------------------------------------

/// A row of CORA's table of the learning: the episode, the time, the losses, return and Q0.
void aux_print_row(std::ostream &log, int64_t episode, double seconds, const RlHistory &h) {
    char line[160];
    std::snprintf(line, sizeof line, "%8lld %9.1fs %12.4g %12.4g %12.4g %12.4g\n",
                  static_cast<long long>(episode), seconds, h.actor_center.back(),
                  h.critic_center.back(), h.reward.back(), h.q0.back());
    log << line;
}

} // namespace


// ===========================================  MAIN  =========================================== //

RlHistory Agent::train(Environment &env, const RlTrainOptions &options, std::ostream *log) {
    // check inputs
    InputChecks checks;
    if (checks.on()) options.validate();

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
