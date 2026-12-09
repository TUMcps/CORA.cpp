// options - the options of set-based reinforcement learning: typed per agent, actor and critic
//
// An agent (DDPG, TD3) is built from a network for its actor, one or two for its critics, and
// options: the algorithm's (gamma, tau, batch size, replay buffer, exploration noise), the actor's
// and the critic's (optimizer, training method and its weights), and for TD3 the target smoothing.
// Every training method has a struct of its own (PointActor, SetActor, AttackActor, PointCritic,
// SetCritic), the variant holds one. Set-based training (Wendl et al.) propagates the noise ball of
// an observation as a zonotope through the actor and the critic; the weights eta and omega are the
// paper's. validate() raises the errors of an invalid option.
//
// Syntax:
//           DdpgOptions o;
//           o.actor.method = SetActor{0.1, 0.5};
//           o.critic.method = SetCritic{};
//           Td3Options o;
//           RlTrainOptions train;
//           o.validate();
//
// Inputs:
//           gamma - the discount factor of the temporal-difference target (default 0.99)
//           tau - the rate of the soft update of the targets (default 0.005)
//           batch_size - the size of a batch (default 64)
//           buffer_size - the size of the replay buffer (default 1000000)
//           noise - the perturbation of the observations: a radius, or generators (n, q)
//           exploration - the noise of the actions:
//             Type::ou         Ornstein-Uhlenbeck noise (default)
//             Type::gaussian   Gaussian noise
//           actor.method - PointActor (DDPG at points), SetActor{eta, omega} or AttackActor
//           critic.method - PointCritic or SetCritic{eta}; a SetCritic needs a SetActor
//           seed - the seed of the exploration, the replay sampling and the attacks
//           episodes - the number of episodes of the training (default 2000)
//
// Outputs:
//           o - the options of an agent; validate raises an error for a value out of its range
//           train - the options of the loop over episodes
//
// See also: cora/nn/rl/agent.h, cora/nn/train/options.h, docs/nn_rl.md
//
// References:
//    [1] M. Wendl, L. Koller, T. Ladner, M. Althoff. "Training verifiably robust agents using
//        set-based reinforcement learning", Transactions on Machine Learning Research, 2026.
//    [2] T. Lillicrap et al. "Continuous control with deep reinforcement learning", ICLR 2016.
//    [3] S. Fujimoto, H. van Hoof, D. Meger. "Addressing function approximation error in
//        actor-critic methods", ICML 2018.
//    [4] A. Pattanaik, Z. Tang, S. Liu, G. Bommannan, G. Chowdhary. "Robust deep reinforcement
//        learning with adversarial attacks", AAMAS 2018.

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   01-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA checks its options in validateRLoptions, here the typed options validate

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/nn/train/options.h"

#include <cstdint>
#include <limits>
#include <string>
#include <variant>

namespace cora::nn::rl {
// The set propagation -----------------------------------------------------------------------------

/// How a network is propagated as a set: lines, errors, backward pass (autograd or the manual one,
/// custom_backward). exact_backprop false holds the lines in either pass; set it with
/// the RL losses' log size, whose exact gradient saturates tanh (docs/nn_rl.md).
struct SetPropagation {
    /// The polynomial method that approximates the activations.
    std::string poly_method = "bounds";

    /// The number of approximation errors that are kept.
    double num_approx_err = std::numeric_limits<double>::infinity();
    /// The order in which the approximation errors are added.
    std::string approx_error_order = "sequential";
    /// Whether the gradient is computed by custom backward passes.
    bool custom_backward = false;
    /// Whether the backpropagation is exact.
    bool exact_backprop = true;
};

/// The radius of the perturbation of an observation: an interval of the half-width `radius` (a
/// scalar), or the generators (n, q) of a zonotope.
struct Noise {
    /// The radius of the perturbation set.
    double radius = 0.1;

    /// The generators of the perturbation set.
    Tensor generators = Tensor();
    /// The scalar the volume losses are divided by: the radius, or the mean over the rows of the
    /// sum of the absolute generators.
    double scale() const;
};

// The actor's method ------------------------------------------------------------------------------

/// The actor maximizes the critic at the points (DDPG).
struct PointActor {};

/// Set-based training of the actor: its output set over the noise ball enters the critic's input,
/// and the loss adds the size of the output set, weighted by eta; omega weighs the size of the
/// actor's own output against that of the critic's value set (the paper's eta and omega).
struct SetActor {
    /// The weight eta of the volume of the set-based loss.
    double eta = 0.1;
    /// The weight omega of the center against the volume.
    double omega = 0.5;
    /// How the set is propagated through the network.
    SetPropagation propagation;
};


// Attacks of the actor ----------------------------------------------------------------------------

/// The baselines of Pattanaik et al.: the actor trains at points but acts on an attacked
/// observation (rand, extreme, naive: the worst of Beta samples by the critic, grad).
struct AttackActor {
    /// The kind of the attack.
    enum class Kind {
        /// A random perturbation.
        rand,
        /// An extreme perturbation.
        extreme,
        /// The naive attack.
        naive,
        /// The gradient attack.
        grad,
    };
    /// The kind of the attack.
    Kind kind = Kind::naive;
    /// The number of samples of the attack.
    int64_t samples = 200;
    /// The shape alpha of the attack.
    double alpha = 4;
    /// The shape beta of the attack.
    double beta = 4;
};

/// The methods of an actor: points, sets or an attack.
using ActorMethod = std::variant<PointActor, SetActor, AttackActor>;

/// The options of an actor.
struct ActorOptions {
    /// The optimizer of the actor.
    OptimizerOptions optim =
        OptimizerOptions::adam(1e-4, 0.9, 0.999, 1e-8, 0.0); // NOLINT(tolerance): Adam's epsilon

    /// The method of the actor.
    ActorMethod method = PointActor{};
};

// The critic's method -----------------------------------------------------------------------------

/// The critic regresses the temporal-difference target at points.
struct PointCritic {};

/// Set-based training of the critic: its input set (the noise ball of the state, the action's set)
/// maps to a value set, whose size adds to the loss with the weight eta; needs a set-based actor.
struct SetCritic {
    /// The weight eta of the volume of the set-based loss.
    double eta = 0.01;
    /// How the set is propagated through the network.
    SetPropagation propagation;
};

/// The methods of a critic: points or sets.
using CriticMethod = std::variant<PointCritic, SetCritic>;

/// The options of a critic.
struct CriticOptions {
    /// The optimizer of the critic.
    OptimizerOptions optim =
        OptimizerOptions::adam(1e-3, 0.9, 0.999, 1e-8, 1e-2); // NOLINT(tolerance): Adam's epsilon

    /// The method of the critic.
    CriticMethod method = PointCritic{};
};


// The agent ---------------------------------------------------------------------------------------

/// The exploration noise: Gaussian, or Ornstein-Uhlenbeck (theta 0.15, step 0.01); its
/// factor decays by `decay` per episode: exponentially in (0, 1], linearly (|decay|) below 0.
struct Exploration {
    /// The kind of the noise.
    enum class Type {
        /// Gaussian noise.
        gaussian,
        /// Ornstein-Uhlenbeck noise.
        ou,
    };
    /// The kind of the noise.
    Type type = Type::ou;
    /// The scale of the noise.
    double scale = 0.2;
    /// The factor by which the noise decays per episode.
    double decay = 1.0;
};

/// What DDPG and TD3 share.
struct AgentOptions {
    /// The discount factor gamma.
    double gamma = 0.99;
    /// The rate tau of the target update.
    double tau = 0.005;
    /// The size of a batch.
    int64_t batch_size = 64;
    /// The size of the replay buffer.
    int64_t buffer_size = 1000000;
    /// The noise of the exploration.
    Noise noise;
    /// The exploration.
    Exploration exploration;
    /// The options of the actor.
    ActorOptions actor;
    /// The options of the critic.
    CriticOptions critic;
    uint64_t seed = 1;       ///< exploration, replay sampling, attacks: seeded CPU generators
    std::string device = ""; ///< "cpu", "cuda", "cuda:1"; empty: where the actor's network is
    int threads = 1; ///< intra-op threads of an update on the CPU (small tensors); 0: torch's own
    /// The number of episodes over which the exploration ramps.
    int ramp_episodes = 0;

    /// Refuses invalid values of the options.
    void validate() const;
};

/// DDPG (Lillicrap et al.).
struct DdpgOptions : AgentOptions {};

/// Where TD3's target smoothing noise acts: on the next observation (the default),
/// or on the target action, as Fujimoto et al. (clipped to
/// +-target_clip).
enum class TargetNoise {
    /// The noise is added to the observation.
    observation,
    /// The noise is added to the action.
    action,
};

/// TD3 (Fujimoto et al.): two critics, the smaller target. The actor is updated at every step
/// (policy_delay 1).
struct Td3Options : AgentOptions {
    /// The scale of the noise of the target.
    double target_noise = 0.2;
    /// Where the noise of the target is added.
    TargetNoise target_noise_on = TargetNoise::observation;
    /// The bound of the noise of the target.
    double target_clip = 0.5;
    /// The number of critic updates per actor update.
    int64_t policy_delay = 1;

    /// Refuses invalid values of the options.
    void validate() const;
};

/// The loop of an agent's training on an environment.
struct RlTrainOptions {
    /// The number of episodes.
    int64_t episodes = 2000;
    /// The number of episodes between prints.
    int64_t print_freq = 50;
    int64_t vis_rate = 0; ///< store the trajectory of every vis_rate-th episode (0: none)

    /// The reward at which the training stops.
    double early_stop = std::numeric_limits<double>::infinity();

    /// Refuses invalid values of the options.
    void validate() const;
};

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
