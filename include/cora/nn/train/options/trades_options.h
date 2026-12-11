// trades_options - TRADES training
//
// TRADES (Zhang et al.): the clean loss plus 1 / lambda times the loss of an attacked output
// against the clean softmax. lambda 0 is the clean loss only.
//
// Syntax:
//           TradesOptions trades{.lambda = 6.0};
//
// Options:
//           objective - the loss; default: mse
//           perturbation - the noise ball of the input
//           pgd - the gradient attack
//           lambda - 1 / lambda weighs the attacked loss; default: 0
//           seed - the seed of the random choices; default: 1
//
// See also: madry_options.h, pgd.h
//
// References:
//    [1] H. Zhang et al. "Theoretically principled trade-off between robustness and accuracy", ICML
//        2019.

// Authors:       Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   11-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA's train options hold these fields in one struct for all methods

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/train/options/objective.h"
#include "cora/nn/train/options/perturbation.h"
#include "cora/nn/train/options/pgd.h"

#include <cstdint>

namespace cora::nn {
/// TRADES ('trades'): loss + 1 / lambda loss of an attacked output against the clean
/// softmax.
struct TradesOptions {
    /// The objective of the mixed training.
    Objective objective;
    /// The perturbation of the input.
    Perturbation perturbation;
    /// The options of the gradient attack.
    Pgd pgd;
    double lambda = 0.0; ///< 0: the clean loss only
    /// The seed of the random choices.
    uint64_t seed = 1;
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
