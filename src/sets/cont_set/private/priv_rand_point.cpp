// priv_rand_point - what the forms of rand_point with a type share
//
// The check refuses a negative number of points and a type other than "standard" and "extreme". The
// subset is the head of a random permutation (Fisher and Yates).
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
// Outputs:
//           idx - k different indices of 0..m-1 in random order
//
// See also: Zonotope::rand_point, ConZonotope::rand_point, ZonoBundle::rand_point

// Authors:       Claude Sonnet 5.5, Claude Opus 5.6
// Written:       06-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA checks the type in each randPoint_

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/cont_set/private/priv_rand_point.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

void priv_check_rand_point(int64_t N, const std::string &type,
                           const std::vector<std::string> &further) {
    // 1. the number of points is not negative
    if (N < 0) {
        CORA_FAIL(Error::wrong_value, "the number of points must be "
                                      "nonnegative, got " +
                                          std::to_string(N));
    }
    // 2. the type is one of those known
    if (type != "standard" && type != "extreme" &&
        std::find(further.begin(), further.end(), type) == further.end()) {
        std::string known = "\"standard\"";
        for (const std::string &name : further) {
            known += ", \"" + name + "\"";
        }
        CORA_FAIL(Error::wrong_value,
                  "unknown type '" + type + "'; use " + known + " or \"extreme\"");
    }
}

std::vector<std::size_t> priv_random_subset(std::size_t m, std::size_t k, Rng &rng) {
    // 1. all indices
    std::vector<std::size_t> idx(m);
    std::iota(idx.begin(), idx.end(), std::size_t{0});
    // 2. entry i swapped with one drawn from i..m-1
    for (std::size_t i = 0; i < k; ++i) {
        const double u = rng.uniform(0.0, double(m - i));
        std::swap(idx[i], idx[i + std::min(m - i - 1, std::size_t(u))]);
    }
    // 3. the first k
    idx.resize(k);
    return idx;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
