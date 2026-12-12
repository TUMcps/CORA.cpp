// pgd - projected gradient descent of the attacking training methods
//
// The gradient attack of the methods that train at an attacked input (madry, trades, sabr):
// projected gradient descent with a number of iterations, a step size and its decay at given
// iterations. 0 iterations leave the random start.
//
// Syntax:
//           Pgd pgd{.iterations = 10, .stepsize = 0.05};
//
// Options:
//           iterations - the number of iterations; >= 0; default: 0
//           stepsize - the step size of the attack; default: 0.01
//           decay - the factor by which the step decays; default: 1
//           decay_at - the iterations (1-based) at which it decays; default: empty
//
// See also: madry_options.h, trades_options.h, sabr_options.h
//
// References: none (the options of a call, not a method)

// Authors:       Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   11-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA names these pgd_* in the options of train

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <cstdint>
#include <vector>

namespace cora::nn {
/// Projected gradient descent: the steps, the step size, its decay factor at the iterations of
/// decay_at (1-based). Steps 0 leave the random start.
struct Pgd {
    /// The number of iterations.
    int64_t iterations = 0;
    /// The step size of the attack.
    // NOLINTNEXTLINE(tolerance): a step size, not a tolerance
    double stepsize = 0.01;
    /// The factor by which the step decays.
    double decay = 1.0;

    /// The iterations at which it decays.
    std::vector<int64_t> decay_at = {};
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
