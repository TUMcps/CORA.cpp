// objective - what a training method minimizes
//
// The loss that every method of training minimizes on the outputs y at the targets t (rows): mean
// squared error, cross entropy of the logits, or a function of the program written with
// differentiable Tensor operations (CustomLoss). objective_of maps a loss name to the objective.
//
// Syntax:
//           Objective o = Objective::cross_entropy();
//           Objective f = Objective::function([](const Tensor &t, const Tensor &c, const Tensor &G)
//           { ... });
//
// Options:
//           mse - 0.5 / B times the sum of (y - t)^2; the default
//           cross_entropy - -1 / B times the sum of t * log_softmax(y), y the logits
//           custom - a function (t, c, G) to a scalar of the program
//
// See also: point_options.h, set_options.h, method_options.h
//
// References: none (the options of a call, not a method)

// Authors:       Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   11-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA's train options name the loss by a string

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <functional>
#include <string>
#include <utility>

namespace cora::nn {
/// A loss of the targets t, the centers c (B, out) and the generators G (B, q, out) of the output
/// set (undefined for points): a scalar, written with differentiable Tensor operations.
using CustomLoss = std::function<Tensor(const Tensor &t, const Tensor &c, const Tensor &G)>;

/// What a method minimizes on the outputs y at the targets t (rows): mse (half the squared error),
/// cross_entropy of the logits, or the program's function.
struct Objective {
    /// The kind of the objective.
    enum class Kind {
        /// The mean squared error.
        mse,
        /// The cross entropy.
        cross_entropy,
        /// A custom loss function.
        custom,
    };
    /// The kind of the objective.
    Kind kind = Kind::mse;
    /// The custom loss function.
    CustomLoss custom = nullptr;

    /// The objective of the mean squared error.
    static Objective mse() { return {}; }

    /// The objective of the cross entropy.
    static Objective cross_entropy() { return {Kind::cross_entropy, nullptr}; }

    /// The objective of a custom function.
    static Objective function(CustomLoss f) { return {Kind::custom, std::move(f)}; }
};

/// Objective of a loss name: 'mse', 'softmax+log' (cross-entropy).
Objective objective_of(const std::string &name);

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
