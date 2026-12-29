// priv_encode_milp - the robustness of a formula on a sampled trace, as mixed-integer rows
//
// Syntax:
//           int r = priv_encode_milp(B, phi, dt, M, states);
//
// Inputs:
//           B - the program that receives the rows
//           phi - a formula over comparisons of linear expressions
//           dt - the time between the samples
//           M - the big-M constant
//           states - the variable of component i at sample k: states[k][i]
//
// Outputs:
//           r - the variable that equals the robustness of the formula
//
// See also: robustness_encoding_milp

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: split from robustness_encoding_milp.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#pragma once

#include "cora/specification/stl.h"
#include "global/priv_milp_builder.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::specification {

/// The samples 0, dt, ..., (N - 1) dt that the formula reads: N.
int64_t priv_milp_samples(const Stl &phi, double dt);

/// Adds the rows of the robustness of phi over the state variables and returns its variable.
int priv_encode_milp(cora::detail::MilpBuilder &B, const Stl &phi, double dt, double M,
                     const std::vector<std::vector<int>> &states,
                     const std::vector<std::string> &names);

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
