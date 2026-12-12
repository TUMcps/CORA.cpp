// noise - the perturbation of an observation
//
// The perturbation of an observation: an interval of the half-width radius, or the generators (n,
// q) of a zonotope. scale() is the scalar that the volume losses are divided by: the radius, or the
// mean over the rows of the sum of the absolute generators.
//
// Syntax:
//           Noise noise{.radius = 0.05};
//
// Options:
//           radius - the half-width of the interval; default: 0.1
//           generators - the generators (n, q) of a zonotope; undefined: the interval
//
// See also: set_propagation.h, agent_options.h
//
// References: none (the options of a call, not a method)

// Authors:       Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   11-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA checks its options in validateRLoptions, here the typed options validate

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

namespace cora::nn::rl {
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

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
