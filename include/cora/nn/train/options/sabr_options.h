// sabr_options - SABR training
//
// SABR (Muller et al.): interval bounds over a small interval around an attack, a fraction lambda
// of the noise ball. It trades the tightness of the bounds against the strength of the attack.
//
// Syntax:
//           SabrOptions sabr{.lambda = 0.4};
//
// Options:
//           objective - the loss; default: mse
//           perturbation - the noise ball of the input
//           pgd - the gradient attack
//           lambda - the fraction of the ball that the interval covers; default: 0
//           custom_backward - custom backward passes; default: false
//           seed - the seed of the random choices; default: 1
//
// See also: gowal_options.h, pgd.h
//
// References:
//    [1] M. N. Muller et al. "Certified training: small boxes are all you need", ICLR 2023.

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
/// SABR ('sabr'): interval bounds over an interval around an attack, the fraction lambda of the
/// ball.
struct SabrOptions {
    /// The objective of the regularized training.
    Objective objective;
    /// The perturbation of the input.
    Perturbation perturbation;
    /// The options of the gradient attack.
    Pgd pgd;
    /// The weight lambda of the regularizer.
    double lambda = 0.0;
    /// Whether the gradient is computed by custom backward passes.
    bool custom_backward = false;
    /// The seed of the random choices.
    uint64_t seed = 1;
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
