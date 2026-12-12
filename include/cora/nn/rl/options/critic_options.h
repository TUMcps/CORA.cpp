// critic_options - the critic of an agent and its training method
//
// The options of a critic: its optimizer and the training method, PointCritic (the
// temporal-difference target at points) or SetCritic (its input set, the noise ball of the state
// and the action's set, maps to a value set whose size adds to the loss with the weight eta [1]); a
// SetCritic needs a set-based actor.
//
// Syntax:
//           CriticOptions critic;
//           critic.method = SetCritic{};
//
// Options:
//           optim - the optimizer; default: Adam, learning rate 1e-3, weight decay 1e-2
//           method - PointCritic or SetCritic{eta, propagation}
//           eta - the weight of the volume; default: 0.01
//
// See also: actor_options.h, set_propagation.h
//
// References:
//    [1] M. Wendl, L. Koller, T. Ladner, M. Althoff. "Training verifiably robust agents using
//        set-based reinforcement learning", Transactions on Machine Learning Research, 2026.

// Authors:       Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   11-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA checks its options in validateRLoptions, here the typed options validate

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/options/set_propagation.h"
#include "cora/nn/train/options/optimizer_options.h"

#include <variant>

namespace cora::nn::rl {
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

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
