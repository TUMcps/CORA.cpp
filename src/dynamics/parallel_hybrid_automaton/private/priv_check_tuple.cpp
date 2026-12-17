// priv_check_tuple - the check of a location tuple of a parallel hybrid automaton
//
// Raises Error::wrong_value if the tuple has not one location per component or a location is out
// of range.
//
// Syntax:
//           priv_check_tuple(PHA, locations);
//
// Inputs:
//           PHA - a parallel hybrid automaton
//           locations - a location of each component, 0-based
//
// See also: location_index, location_product

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA numbers the tuples inside locationProduct and reach

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/global/error.h"
#include "dynamics/parallel_hybrid_automaton/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

void priv_check_tuple(const ParallelHybridAutomaton &PHA, const std::vector<int64_t> &locations) {
    // 1. one location per component
    bool ok = locations.size() == PHA.components().size();
    // 2. each in range
    for (std::size_t i = 0; ok && i < locations.size(); ++i) {
        ok = locations[i] >= 0 && locations[i] < int64_t(PHA.components()[i].locations().size());
    }
    // 3. else refused
    if (!ok) {
        CORA_FAIL(Error::wrong_value, "a location tuple needs one location of each of the " +
                                          std::to_string(PHA.components().size()) + " components");
    }
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
