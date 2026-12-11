// madry_options - PGD adversarial training
//
// Adversarial training of Madry et al.: the loss at the end of a gradient attack inside the noise
// ball. Choose it as the standard empirical baseline against set-based training.
//
// Syntax:
//           MadryOptions madry{.pgd = {.iterations = 10}};
//
// Options:
//           objective - the loss; default: mse
//           perturbation - the noise ball of the input
//           pgd - the gradient attack
//           seed - the seed of the random choices; default: 1
//
// See also: pgd.h, perturbation.h, trades_options.h
//
// References:
//    [1] A. Madry et al. "Towards deep learning models resistant to adversarial attacks", ICLR
//        2018.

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
/// PGD adversarial training ('madry'): the loss at the end of an attack inside the ball.
struct MadryOptions {
    /// The objective of the adversarial training.
    Objective objective;
    /// The perturbation of the input.
    Perturbation perturbation;
    /// The options of the gradient attack.
    Pgd pgd;
    /// The seed of the random choices.
    uint64_t seed = 1;
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
