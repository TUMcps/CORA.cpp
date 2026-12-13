// train - trains the agent in an environment
//
// The loop over episodes of the environment, each a reset, then act with exploration, store and
// update after every step once the buffer has a batch, until all environments are done; per
// episode the mean losses, the return and the value of the first action are recorded, and the
// training stops early once the returns stall. Raises Error::dimension_mismatch if the
// environment's observations and actions do not fit the actor.
//
// Syntax:
//           RlHistory h = agent.train(env);
//           RlHistory h = agent.train(env, options);
//           RlHistory h = agent.train(env, options, verbose);
//
// Inputs:
//           env - an Environment of the agent's sizes
//           options - RlTrainOptions; optional
//           verbose - whether the CORA table of the learning is printed; optional, default: false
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
// Last update:   13-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/agents/@agentRL/train.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/global/table.h"
#include "cora/nn/rl/agent.h"
#include "cora/nn/rl/environment.h"
#include "cora/nn/rl/options/rl_train_options.h"
#include "nn/rl/agent/private/priv_thread_scope.h"

#include "cora/global/error.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace cora::nn::rl {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The exploration and the early stop --------------------------------------------------------------

/// The exploration factor after an episode: exponential decay in (0, 1], linear below 0.
double aux_exploration_factor(double factor, double decay) {
    return decay > 0 ? factor * decay : std::max(0.0, factor + decay);
}

/// Whether the last early_stop + 1 returns of the history vary by less than 1% of their mean
/// (with the sample standard deviation).
bool aux_stalled(const std::vector<double> &reward, double early_stop) {
    const double window = early_stop + 1.0;
    if (std::isinf(early_stop) || double(reward.size()) <= early_stop + 1.0) {
        return false;
    }
    const std::size_t count = std::size_t(window);
    double mean = 0.0, sum = 0.0;
    for (std::size_t i = reward.size() - count; i < reward.size(); ++i) {
        mean += reward[i];
    }
    mean /= double(count);
    for (std::size_t i = reward.size() - count; i < reward.size(); ++i) {
        sum += (reward[i] - mean) * (reward[i] - mean);
    }
    return std::sqrt(sum / double(count - 1)) < std::abs(0.01 * mean);
}


// The table -------------------------------------------------------------------------------------

/// The row of an episode: its number, the time, the losses, the return and Q0.
std::vector<TableCell> aux_row(int64_t episode, double seconds, const RlHistory &h) {
    return {episode,         seconds,    h.actor_center.back(), h.critic_center.back(),
            h.reward.back(), h.q0.back()};
}


// The episodes ------------------------------------------------------------------------------------

/// What one episode leaves: the returns of the environments, the summed losses over the updates and
/// their number, and Q0.
struct EpisodeStats {
    torch::Tensor returns, sums;
    int64_t updates = 0, actor_updates = 0;
    double q0 = 0.0;
};

/// The weights of the sizes of the sets of the actor and the critics at the scale.
void aux_scale_weights(Agent &agent, double scale) {
    agent.actor().set_weight_scale(scale);
    for (std::size_t i = 0; i < agent.num_critics(); ++i) {
        agent.critic(i).set_weight_scale(scale);
    }
}

/// One episode: reset, then act, store and update until all environments are done.
EpisodeStats aux_run_episode(Agent &agent, Environment &env, const RlTrainOptions &options,
                             int64_t episode, double factor) {
    // the environments, the exploration noise and the running flags of the episode
    const torch::TensorOptions &opts = agent.tensor_options();
    const int64_t N = env.num_envs(), m = agent.actor().network().output_dim();
    torch::Tensor obs = env.reset().to(opts);
    torch::Tensor e = torch::zeros({N, m}, opts);
    torch::Tensor active =
        torch::ones({N}, torch::TensorOptions().dtype(torch::kBool).device(opts.device()));
    EpisodeStats s;
    s.returns = torch::zeros({N}, opts);
    s.sums = torch::zeros({4}, opts);
    bool first = true;
    while (active.any().item<bool>()) {
        // act with the exploration noise, then step the environments
        e = agent.next_exploration(e);
        const torch::Tensor action = agent.explore(obs, e, factor);
        const StepResult step = env.step(action);
        const torch::Tensor next = step.observation.to(opts);
        const torch::Tensor reward = step.reward.to(opts);
        const torch::Tensor terminated = step.terminated.to(opts);
        const torch::Tensor done =
            (step.terminated | step.truncated).to(active.device()).to(torch::kBool);
        // the transitions of the environments that were running
        const torch::Tensor rows = active.nonzero().squeeze(1);
        agent.observe(obs.index_select(0, rows), action.index_select(0, rows),
                      reward.index_select(0, rows), next.index_select(0, rows),
                      terminated.index_select(0, rows));
        if (first) {
            // Q0: the critic's value of the first action, before any update of it
            s.q0 = agent.critic(0).value(obs, action).mean().item<double>();
            first = false;
        }
        // the returns and the stop of the environments that are done
        s.returns = s.returns + reward * active.to(opts.dtype());
        active = active & ~done;
        if (options.vis_rate > 0 && episode % options.vis_rate == 0) {
            agent.buffer().store_visual(next.slice(0, 0, 1), episode);
        }
        obs = next;
        if (agent.ready()) {
            const UpdateResult u = agent.update();
            s.sums =
                s.sums + torch::stack({u.critic_center, u.critic_vol, u.actor_center, u.actor_vol});
            ++s.updates;
            s.actor_updates += u.actor_updated ? 1 : 0;
        }
    }
    return s;
}

/// The history gets the episode: the means of the losses over the updates, the return and the
/// value of the start state.
void aux_record_episode(RlHistory &history, const EpisodeStats &s) {
    const torch::Tensor host = s.sums.to(torch::kCPU, torch::kFloat64);
    const double *mean = host.data_ptr<double>();
    const double per = double(std::max<int64_t>(s.updates, 1));
    const double per_actor = double(std::max<int64_t>(s.actor_updates, 1));
    history.critic_center.push_back(mean[0] / per);
    history.critic_vol.push_back(mean[1] / per);
    history.actor_center.push_back(mean[2] / per_actor);
    history.actor_vol.push_back(mean[3] / per_actor);
    history.reward.push_back(s.returns.mean().item<double>());
    history.q0.push_back(s.q0);
}

/// The episodes of the training: the weights of the sets ramp up, the exploration decays, until
/// the return stops changing.
RlHistory aux_run_episodes(Agent &agent, Environment &env, const RlTrainOptions &options,
                           bool verbose, std::chrono::steady_clock::time_point started) {
    const auto elapsed = [&] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    };
    RlHistory history;
    double factor = 1.0;
    // the table of the episodes, if verbose
    std::unique_ptr<Table> table;
    if (verbose) {
        table = std::make_unique<Table>(
            "reinforcement learning",
            std::vector<std::string>{"episode", "time [s]", "actor loss", "critic loss", "reward",
                                     "Q0"},
            std::vector<std::string>{"i", ".1f", ".4g", ".4g", ".4g", ".4g"},
            TableOptions{.verbose = true});
        table->print_header();
    }
    // the episodes
    for (int64_t episode = 1; episode <= options.episodes; ++episode) {
        // the ramp of the weights of the sizes of the sets
        const double ramp =
            agent.options().ramp_episodes > 0
                ? std::min(1.0, double(episode - 1) / double(agent.options().ramp_episodes))
                : 1.0;
        aux_scale_weights(agent, ramp);
        factor = aux_exploration_factor(factor, agent.options().exploration.decay);
        aux_record_episode(history, aux_run_episode(agent, env, options, episode, factor));
        // a row every print_freq episodes; the end when the return stalls
        if (table && episode % options.print_freq == 0) {
            table->print_row(aux_row(episode, elapsed(), history));
        }
        if (aux_stalled(history.reward, options.early_stop)) {
            history.stopped_early = true;
            break;
        }
    }
    // the time, and the closing line of the table
    history.train_time = elapsed();
    if (table) {
        char line[96];
        std::snprintf(line, sizeof line, "done: %zu episodes in %.1f s", history.reward.size(),
                      history.train_time);
        table->print_footer(std::string(line) + (history.stopped_early
                                                     ? ", stopped early: the return of the last "
                                                       "episodes did not change"
                                                     : ""));
    }
    return history;
}

/// Raises if the options are invalid or the environment does not fit the actor.
void aux_check_environment(const Environment &env, const NeuralNetwork &actor) {
    const int64_t n = actor.input_dim(), m = actor.output_dim();
    if (!(env.observation_dim() == n && env.action_dim() == m)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the environment has " + std::to_string(env.observation_dim()) +
                      " observations and " + std::to_string(env.action_dim()) +
                      " actions, the actor " + std::to_string(n) + " and " + std::to_string(m));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

RlHistory Agent::train(Environment &env, const RlTrainOptions &options, bool verbose) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        options.validate();
    }

    // 1. fail if the environment does not fit the actor
    aux_check_environment(env, actor_->network());
    // 2. the threads of the run
    const ThreadScope threads(options_.threads);
    // 3. the clock of the table
    const auto started = std::chrono::steady_clock::now();
    // 4. the buffer starts empty
    buffer_->reset();
    // 5. the episodes, until the return stops changing
    RlHistory history = aux_run_episodes(*this, env, options, verbose, started);
    // 6. the weights are back to their full size
    aux_scale_weights(*this, 1.0);
    // 7. the history of the training
    return history;
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
