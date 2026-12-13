// priv_dimension_set - why a lift of a set given by its dimension alone is refused
//
// Syntax:
//           check_lift(n, N, dims);
//
// Inputs:
//           n - the dimension of the set
//           N - the dimension of the larger space
//           dims - the position (0-based) of each of the n dimensions of the set in it
//
// See also: sets/dimension_set.h, EmptySet::lift, Fullspace::lift

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's emptySet and fullspace each check their lift themselves.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/sets/dimension_set.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets::detail {


// ===========================================  MAIN  =========================================== //

void check_lift(int64_t n, int64_t N, const std::vector<int64_t> &dims) {
    // 1. the larger space is not smaller than the set
    if (N < n) {
        CORA_FAIL(Error::wrong_value, "the space of " + std::to_string(N) +
                                          " dimensions must not be smaller than the set of " +
                                          std::to_string(n));
    }
    // 2. one position per dimension of the set
    if (static_cast<int64_t>(dims.size()) != n) {
        CORA_FAIL(Error::wrong_value, "one position per dimension of the set is needed, got " +
                                          std::to_string(dims.size()) + " for " +
                                          std::to_string(n));
    }
    // 3. every position lies in the larger space
    for (const int64_t d : dims) {
        if (d < 0 || d >= N) {
            CORA_FAIL(Error::wrong_value, "the position " + std::to_string(d) + " is not in [0, " +
                                              std::to_string(N) + ")");
        }
    }
}

} // namespace cora::sets::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
