// priv_check_list - the checks of lists and square matrices of Taylor models
//
// The checks of a list and of a square matrix of Taylor models, shared by the functions of Taylm.
//
// See also: priv_check_list.cpp

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/taylm/taylm.h"

#include <vector>

namespace cora::sets {

/// Raises unless T holds at least one model and all range over the same variables.
void priv_check_list(const std::vector<Taylm> &T);

/// Raises unless A is a square matrix of at least one row of models over the same variables.
void priv_check_list(const std::vector<std::vector<Taylm>> &A);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
