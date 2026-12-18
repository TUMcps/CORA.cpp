// location_tuple - the location tuple of an index of a parallel hybrid automaton
//
// The digits of the index in the mixed radix of the numbers of locations, component 0 the fastest
// (the inverse of location_index). Raises Error::wrong_value for an index out of range.
//
// Syntax:
//           locations = PHA.location_tuple(i);
//
// Inputs:
//           PHA - a parallel hybrid automaton
//           i - the index of a location tuple, in [0, number_of_locations())
//
// Outputs:
//           locations - a location of each component, 0-based
//
// See also: location_index, number_of_locations

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA numbers the tuples inside locationProduct and reach

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if no location tuple has the index.
void aux_check_index(int64_t index, int64_t count) {
    if (!(index >= 0 && index < count)) {
        CORA_FAIL(Error::wrong_value, "no location tuple has the index " + std::to_string(index));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<int64_t> ParallelHybridAutomaton::location_tuple(int64_t index) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_index(index, number_of_locations());
    }

    // 1. the tuple
    std::vector<int64_t> out;
    // 2. the digits of the index, component 0 the fastest
    for (const HybridAutomaton &HA : components_) {
        const auto L = int64_t(HA.locations().size());
        out.push_back(index % L);
        index /= L;
    }
    // 3. the tuple of the index
    return out;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
