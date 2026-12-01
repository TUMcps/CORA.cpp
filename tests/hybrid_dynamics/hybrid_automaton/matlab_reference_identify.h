// matlab_reference_identify - values of MATLAB CORA for hybridAutomaton.identify
//
// MATLAB R2024b, CORA v2026.1.0.
// Six exact runs of the bouncing ball (x'' = -9.81, v := -0.75 v at the floor) from the initial
// states x0 below, sampled every 0.01 up to 2: CORA's identify finds the number of locations below,
// and the runs of its automaton (simulate from x0 in bestInitialMode) are, over the first second,
// at the mean distance below from the data.
//
// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

#include <vector>

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

namespace matlab_reference_identify {

/// The initial states (6, 2): height and velocity.
inline const std::vector<double> x0 = {1.2, 0.5,  1.5, -0.3, 1.8, 0.8,
                                       1.1, -0.6, 1.6, 0.0,  1.9, 0.4};

/// The locations of CORA's automaton.
inline constexpr int locations = 2;

/// The mean distance of CORA's runs to the data over the first second.
inline constexpr double error = 0.1638493813737722;

} // namespace matlab_reference_identify

// ---------------------------------------  END OF CODE  ---------------------------------------- //
