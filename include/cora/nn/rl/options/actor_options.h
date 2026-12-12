// actor_options - the actor of an agent and its training method
//
// The options of an actor: its optimizer and the training method, one of PointActor (DDPG at
// points), SetActor (set-based training: the loss adds the size of the output set over the noise
// ball, weighted by eta, with omega weighing the actor's own output against the critic's value set
// [1]) and AttackActor (the baselines of Pattanaik et al. [2]: the actor trains at points but acts
// on an attacked observation). The structs of the methods are a few lines each and share this
// header.
//
// Syntax:
//           ActorOptions actor;
//           actor.method = SetActor{0.1, 0.5};
//
// Options:
//           optim - the optimizer; default: Adam, learning rate 1e-4
//           method - PointActor, SetActor{eta, omega, propagation} or AttackActor{kind, samples,
//             alpha, beta}
//           eta - the weight of the volume; default: 0.1
//           omega - the weight of the center against the volume; default: 0.5
//           kind - the attack: rand, extreme, naive or grad; default: naive
//           samples - the samples of the attack; default: 200
//           alpha, beta - the shapes of the attack; default: 4, 4
//
// See also: critic_options.h, set_propagation.h
//
// References:
//    [1] M. Wendl, L. Koller, T. Ladner, M. Althoff. "Training verifiably robust agents using
//        set-based reinforcement learning", Transactions on Machine Learning Research, 2026.
//    [2] A. Pattanaik, Z. Tang, S. Liu, G. Bommannan, G. Chowdhary. "Robust deep reinforcement
//        learning with adversarial attacks", AAMAS 2018.

// Authors:       Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   11-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA checks its options in validateRLoptions, here the typed options validate

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/options/set_propagation.h"
#include "cora/nn/train/options/optimizer_options.h"

#include <cstdint>
#include <variant>

namespace cora::nn::rl {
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

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
