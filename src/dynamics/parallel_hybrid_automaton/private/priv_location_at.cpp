// priv_location_at - the location products of a parallel hybrid automaton, built when first asked
//
// reach and simulate ask for locations by index; the product of a tuple is built once, on the
// first request, and kept for the rest of the call (the map keeps its address).
//
// Syntax:
//           at = priv_location_at(PHA, cache);
//
// Inputs:
//           PHA - a parallel hybrid automaton
//           cache - the products built so far, filled by at
//
// Outputs:
//           at - the location of an index
//
// See also: ParallelHybridAutomaton::location_product, priv_reach_queue

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA builds the product in its reach loop and keeps it in a list

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "dynamics/hybrid_automaton/private/priv.h"
#include "dynamics/parallel_hybrid_automaton/private/priv.h"

#include <cstdint>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

LocationAt priv_location_at(const ParallelHybridAutomaton &PHA, ProductCache &cache) {
    // 1. the product of the tuple of the index, built on its first request
    return [&PHA, &cache](int64_t index) -> const Location & {
        auto found = cache.find(index);
        if (found == cache.end()) {
            found = cache.emplace(index, PHA.location_product(PHA.location_tuple(index))).first;
        }
        return found->second;
    };
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
