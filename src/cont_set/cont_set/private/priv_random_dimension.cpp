// priv_random_dimension - the dimension CORA's generateRandom draws when none is given
//
// See also: priv_random_dimension.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the dimension that generateRandom draws.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/cont_set/private/priv_random_dimension.h"
#include "cora/global/rng.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

int64_t priv_random_dimension(Rng &rng, int64_t maximum) {
    double u = 0.0;
    rng.uniform(&u, 1, 0.0, 1.0);
    return std::min<int64_t>(
        maximum, 1 + static_cast<int64_t>(std::floor(static_cast<double>(maximum) * u)));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
