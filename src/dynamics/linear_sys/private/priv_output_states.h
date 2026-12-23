// priv_output_states - the states that the rows of an output can see
//
// See also: priv_output_states.cpp

// Authors:       Claude Opus 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_verifyRA_supportFunc.m
// CORALean: ContDynamics/LinearSys/Operations/OutputStates.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <vector>

namespace cora::dynamics {

/// The states that a row C_s C x reads, in increasing order, and those that the derivative of one
/// of these reads, and so on. Cs is row-major with a row for each halfspace of the output.
std::vector<int64_t> priv_output_states(const LinearSys &sys, const std::vector<double> &Cs);

/// The system x' = A x + B u, y = C x of the chosen states alone; without C the output is cut too.
LinearSys priv_select_states(const LinearSys &sys, const std::vector<int64_t> &states);

/// The set in the coordinates `states`.
sets::Zonotope priv_select_states(const sets::Zonotope &Z, const std::vector<int64_t> &states);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
