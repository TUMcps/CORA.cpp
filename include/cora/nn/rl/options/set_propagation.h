// set_propagation - how a network is propagated as a set in reinforcement learning
//
// How the actor or the critic is propagated as a set in set-based training [1]: the line of an
// activation, the approximation errors that are kept, and the backward pass (autograd's or the
// manual one). exact_backprop false holds the lines in either pass; set it with the RL losses' log
// size, whose exact gradient saturates tanh.
//
// Syntax:
//           SetPropagation p{.poly_method = "singh"};
//
// Options:
//           poly_method - the line of an activation, "bounds" or "singh"; default: "bounds"
//           num_approx_err - the number of approximation errors that are kept; default: inf
//           approx_error_order - the order in which errors are added; default: "sequential"
//           custom_backward - custom backward passes; default: false
//           exact_backprop - the exact backpropagation through the lines; default: true
//
// See also: actor_options.h, critic_options.h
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

#include <limits>
#include <string>

namespace cora::nn::rl {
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

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
