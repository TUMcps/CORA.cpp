// priv_rand_point - what the forms of rand_point with a type share
//
// Syntax:
//           priv_check_rand_point(N, type);
//           idx = priv_random_subset(m, k, rng);
//
// Inputs:
//           N - the number of points
//           type - "standard" or "extreme"
//           m - the size of the list
//           k - the number of entries to draw, at most m
//           rng - the random number generator
//
// See also: Zonotope::rand_point, ConZonotope::rand_point, ZonoBundle::rand_point

// Authors:       Claude Sonnet 5.5, Claude Opus 5.6
// Written:       06-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA checks the type in each randPoint_

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //


#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora {
class Rng;
} // namespace cora

namespace cora::sets {

/// Raises Error::wrong_value for a negative number of points or a type other than "standard",
/// "extreme" and the further ones of the class.
void priv_check_rand_point(int64_t N, const std::string &type,
                           const std::vector<std::string> &further = {});

/// k different indices of 0..m-1, drawn uniformly, in random order.
std::vector<std::size_t> priv_random_subset(std::size_t m, std::size_t k, Rng &rng);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
