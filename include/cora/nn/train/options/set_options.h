// set_options - set-based training
//
// Set-based training [1]: the loss is (1 - tau) times the loss of the center of the output set plus
// tau times its size, where the output set is the image of a zonotope around the input. The
// generators of the zonotope are chosen by InitGens (the box, random, or by sensitivity), the size
// by VolumeHeuristic (the interval or the Frobenius radius of the generators). Choose it to train a
// network that is robust in the noise ball, verified by its own propagation.
//
// Syntax:
//           SetOptions set;
//           set.perturbation.noise = 0.1;
//           set.tau = 0.1;
//
// Options:
//           objective - the loss of the center; default: mse
//           perturbation - the noise ball of the input
//           tau - the weight of the volume, in [0, 1]; default: 0
//           volume_heuristic - interval or f_radius; default: f_radius
//           init_gens - l_inf, random or sensitivity; default: l_inf
//           num_init_gens - the number of initial generators; default: inf
//           num_approx_err - the number of approximation errors that are kept; default: inf
//           poly_method - "bounds" or "singh"; default: "bounds"
//           approx_error_order - "sequential" or "length"; default: "sequential"
//           interval_center - the errors without a generator count in the size; default: false
//           custom_backward - the custom backward pass of backprop_zonotope_batch; default: false
//           exact_backprop - the exact backpropagation through the lines; default: true
//           seed - the seed of the random generators; default: 1
//
// See also: point_options.h, perturbation.h, objective.h
//
// References:
//    [1] L. Koller, T. Ladner, M. Althoff. "Set-based training for neural network verification",
//        Transactions on Machine Learning Research, 2025.

// Authors:       Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   11-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA's train options hold these fields in one struct for all methods

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/train/options/objective.h"
#include "cora/nn/train/options/perturbation.h"

#include <cstdint>
#include <limits>
#include <string>

namespace cora::nn {
/// The generators of the input zonotopes of set-based training: the box (l_inf), random
/// generators, or the num_init_gens inputs of the largest gradient (sensitivity).
enum class InitGens {
    /// Initial generators along the axes.
    l_inf,
    /// Initial generators chosen at random.
    random,
    /// Initial generators by the sensitivity of the network.
    sensitivity,
};

/// The size of the output set in the loss of set-based training: the sum of the absolute generators
/// (interval) or the Frobenius norm of the generator matrix (f_radius).
enum class VolumeHeuristic {
    /// The volume as the size of the interval.
    interval,
    /// The volume as the Frobenius radius of the generators.
    f_radius,
};

/// Set-based training ('set'): (1 - tau) loss of the output set's center + tau times its
/// size.
struct SetOptions {
    /// The objective of the set-based training.
    Objective objective;
    /// The perturbation of the input.
    Perturbation perturbation;
    /// The weight tau of the volume.
    double tau = 0.0;
    /// The heuristic of the volume.
    VolumeHeuristic volume_heuristic = VolumeHeuristic::f_radius;
    /// How the initial generators are chosen.
    InitGens init_gens = InitGens::l_inf;

    /// The number of initial generators.
    double num_init_gens = std::numeric_limits<double>::infinity();

    /// The number of approximation errors that are kept.
    double num_approx_err = std::numeric_limits<double>::infinity();
    std::string poly_method = "bounds";            ///< "bounds" or "singh"
    std::string approx_error_order = "sequential"; ///< or "length"
    /// Whether the errors without a generator (num_approx_err) count in the size
    /// (interval_center); else they are dropped.
    bool interval_center = false;
    /// The backward pass of backprop_zonotope_batch (a custom autograd function with the weights'
    /// gradients) instead of autograd's, with exact_backprop.
    bool custom_backward = false;
    /// Exact backpropagation, in either backward pass: through the activations' lines (default,
    /// the best with the F-radius size), or false: the lines held (detached for autograd).
    bool exact_backprop = true;
    uint64_t seed = 1; ///< the random generators
};

/// The volume heuristic of a name.
VolumeHeuristic volume_heuristic_of(const std::string &name);

/// The way of choosing initial generators of a name.
InitGens init_gens_of(const std::string &name);

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
