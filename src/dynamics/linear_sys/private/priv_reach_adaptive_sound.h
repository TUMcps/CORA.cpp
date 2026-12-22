// priv_reach_adaptive_sound - adaptive sound reach of a linear system within an error bound [1]
//
// The steps of priv_verify_zonotope_step on a grid of 2^N cells: level i has the step size T / 2^i,
// a halving, which rounds nothing, and its enclosures are computed once. A trial is a step and its
// error; too large, and the step is halved; with room for twice the error, the next step doubles
// where it is aligned. The error is that of [1, Alg. 2] read off the set in the outputs: twice the
// spans of the linear combination, twice the box of the curvature and rounding, the input's share
// of the step, the input's later orders so far (within half the bound) and the bound of the
// reduction (a quarter of it). The sets are enclosures; the error is the paper's bound of their
// distance to the reachable outputs, computed at nearest.
//
// Syntax:
//           auto steps = priv_reach_adaptive_sound(stepper, options);
//
// Inputs:
//           stepper - the steps of the system
//           options - the horizon, the error bound, the levels, the cells that need no sets and the
//                     largest number of trials
//
// Outputs:
//           steps - the steps in order, each with its error and its output sets; none if a step of
//                   the finest level exceeds the bound or has no enclosure, the trials ran out or a
//                   scale of A is not positive
//
// See also: priv_verify_zonotope_step, priv_verify_ra_zonotope
//
// References:
//    [1] M. Wetzlinger et al. "Fully automated verification of linear systems using inner- and
//        outer-approximations of reachable sets", IEEE TAC, 2023.

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_reach_adaptive.m
// CORALean: ContDynamics/LinearSys/Operations/ReachAdaptiveSoundFloat.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_verify_zonotope_step.h"

#include <array>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace cora::dynamics {

/// A stretch [from, to] of the 2^N cells of the horizon.
using CellStretch = std::array<int64_t, 2>;

/// What the adaptive reach is asked for.
struct AdaptiveSoundOptions {
    double t_final = 0;            ///< the horizon T
    double error = 0;              ///< the bound of the error of every set
    int levels = 30;               ///< the finest level N <= 62: 2^N cells
    std::vector<CellStretch> skip; ///< the stretches where no sets are needed
    int64_t max_trials = 1000000;  ///< the largest number of trials
};

/// A step over the cells [start, start + width] (LinearSys.AdaptiveSoundStep).
struct AdaptiveSoundStep {
    int64_t start = 0, width = 0;
    double dt = 0;        ///< the step size
    double budget = 0;    ///< the budget of the reduction of the input's generators
    double error = 0;     ///< the error of the set over the step (at its end, for a skipped step)
    double error_end = 0; ///< the error of the set at the end
    std::optional<std::pair<VerifyZono, VerifyZono>> sets; ///< over the step and at its end
};

/// The steps over [0, T], every error within the bound; empty if there are none.
std::optional<std::vector<AdaptiveSoundStep>>
priv_reach_adaptive_sound(VerifyZonotopeStepper &stepper, const AdaptiveSoundOptions &options);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
