// location_index - the index of a location tuple of a parallel hybrid automaton
//
// The tuple (l_0, ..., l_{k-1}) has the index sum_i l_i prod_{j < i} L_j, L_j the number of
// locations of component j: component 0 is the fastest digit. Raises Error::wrong_value for a
// tuple of another length or a location out of range.
//
// Syntax:
//           i = PHA.location_index(locations);
//
// Inputs:
//           PHA - a parallel hybrid automaton
//           locations - a location of each component, 0-based
//
// Outputs:
//           i - the index of the tuple
//
// See also: location_tuple, location_product

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA numbers the tuples inside locationProduct and reach

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/global/settings.h"
#include "dynamics/parallel_hybrid_automaton/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

int64_t ParallelHybridAutomaton::location_index(const std::vector<int64_t> &locations) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_tuple(*this, locations);
    }

    // 1. the sum so far and the weight of the next digit
    int64_t index = 0, weight = 1;
    // 2. the digits of the tuple, component 0 the fastest
    for (std::size_t i = 0; i < locations.size(); ++i) {
        index += locations[i] * weight;
        weight *= int64_t(components_[i].locations().size());
    }
    // 3. the index
    return index;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
