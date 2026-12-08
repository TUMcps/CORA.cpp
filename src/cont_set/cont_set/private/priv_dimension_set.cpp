// priv_dimension_set - why a lift of a set given by its dimension alone is refused
//
// Syntax:
//           check_lift(n, N, dims, "lift");
//
// Inputs:
//           n - the dimension of the set
//           N - the dimension of the larger space
//           dims - the position (0-based) of each of the n dimensions of the set in it
//
// See also: cont_set/dimension_set.h, EmptySet::lift, Fullspace::lift

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's emptySet and fullspace each check their lift themselves.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/dimension_set.h"
#include "cora/global/error.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets::detail {


// ===========================================  MAIN  =========================================== //

void check_lift(int64_t n, int64_t N, const std::vector<int64_t> &dims, const char *operation) {
    // 1. the message prefix
    const std::string name = std::string(operation) + ": ";
    // 2. the larger space is not smaller than the set
    if (N < n) {
        CORA_FAIL(Error::wrong_value, name + "the space of " + std::to_string(N) +
                                          " dimensions must not be smaller than the set of " +
                                          std::to_string(n));
    }
    // 3. one position per dimension of the set
    if (static_cast<int64_t>(dims.size()) != n) {
        CORA_FAIL(Error::wrong_value,
                  name + "one position per dimension of the set is needed, got " +
                      std::to_string(dims.size()) + " for " + std::to_string(n));
    }
    // 4. every position lies in the larger space
    for (const int64_t d : dims) {
        if (d < 0 || d >= N) {
            CORA_FAIL(Error::wrong_value, name + "the position " + std::to_string(d) +
                                              " is not in [0, " + std::to_string(N) + ")");
        }
    }
}

} // namespace cora::sets::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
