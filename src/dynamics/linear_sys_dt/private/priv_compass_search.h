// priv_compass_search - derivative-free search of the least cost in a box
//
// Syntax:
//           int evaluations = priv_compass_search(x, lower, upper, step, least_step, n, improves);
//
// See also: conf_synth_gray.cpp, conform_gray.cpp

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the search of the grey-box syntheses, where CORA calls fmincon.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <functional>
#include <vector>

namespace cora::dynamics {

/// Moves x along one coordinate at a time by +-step within [lower, upper] while improves(x) holds,
/// else halves the step, until it is at most least_step or max_evaluations calls were made.
/// improves(x) tells whether x has a lower cost than all points before; returns the calls.
int priv_compass_search(std::vector<double> x, const std::vector<double> &lower,
                        const std::vector<double> &upper, double step, double least_step,
                        int max_evaluations,
                        const std::function<bool(const std::vector<double> &)> &improves);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
