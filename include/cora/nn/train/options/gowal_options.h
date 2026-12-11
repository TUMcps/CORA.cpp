// gowal_options - interval bound propagation training
//
// Training by interval bound propagation (Gowal et al.): kappa times the clean loss plus (1 -
// kappa) times the loss of the worst case over the interval bounds of the output. kappa ramps from
// 1 at the start of the noise to its value. Choose it for a cheap, loose certificate.
//
// Syntax:
//           GowalOptions gowal{.kappa = 0.5};
//
// Options:
//           objective - the loss; default: mse
//           perturbation - the noise ball of the input
//           kappa - the weight of the clean loss at the end of the ramp-up; default: 0.5
//           custom_backward - backprop_interval_batch as the backward pass; default: false
//
// See also: perturbation.h, set_options.h
//
// References:
//    [1] S. Gowal et al. "On the effectiveness of interval bound propagation for training
//        verifiably robust models", arXiv:1810.12715, 2018.

// Authors:       Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   11-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA's train options hold these fields in one struct for all methods

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/train/options/objective.h"
#include "cora/nn/train/options/perturbation.h"

namespace cora::nn {
/// Interval bound propagation ('gowal'): kappa loss + (1 - kappa) loss of the worst case
/// over the interval bounds, kappa ramped from 1 at the start of the noise to this value.
struct GowalOptions {
    /// The objective of the training with a margin.
    Objective objective;
    /// The perturbation of the input.
    Perturbation perturbation;
    /// The weight kappa between the objectives.
    double kappa = 0.5;
    bool custom_backward = false; ///< backprop_interval_batch as the backward pass
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
