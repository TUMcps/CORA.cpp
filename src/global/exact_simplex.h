// exact_simplex - a linear program solved over the rationals
//
// See also: exact_simplex.cpp

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/exact_rational.h"

#include <cstddef>
#include <optional>
#include <vector>

namespace cora {

/// The least cost'y over y >= 0 with M y = t (M by rows), or the point reached after `most` steps;
/// none if no point is found.
std::optional<std::vector<ExactRational>>
exact_simplex(const std::vector<std::vector<ExactRational>> &M, const std::vector<ExactRational> &t,
              const std::vector<ExactRational> &cost, std::size_t most);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
