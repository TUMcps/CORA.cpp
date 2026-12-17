// basic - the small functions of ParallelHybridAutomaton: its sizes
//
// Syntax:
//           n = PHA.dim();
//           m = PHA.input_dim();
//           L = PHA.number_of_locations();
//
// Inputs:
//           PHA - a parallel hybrid automaton
//
// Outputs:
//           n - the number of joint states
//           m - the number of global inputs
//           L - the number of location tuples
//
// See also: parallel_hybrid_automaton

// CORA.cpp only: the small members of the class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "dynamics/hybrid_automaton/private/priv_binds.h"

#include <cstdint>
#include <vector>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

// ===========================================  dim  ========================================== //
// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

/// The number of joint states: the sum of those of the components.
int64_t ParallelHybridAutomaton::dim() const {
    // 1. the sum of the states of the components
    int64_t n = 0;
    // 2. each component adds its states
    for (const HybridAutomaton &HA : components_) {
        n += HA.dim();
    }
    // 3. the number of joint states
    return n;
}


// ========================================  input_dim  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

/// The number of global inputs: the largest global input bound plus one.
int64_t ParallelHybridAutomaton::input_dim() const { return priv_global_inputs(input_binds_); }


// ===================================  number_of_locations  ================================== //
// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

/// The number of location tuples: the product of the numbers of locations.
int64_t ParallelHybridAutomaton::number_of_locations() const {
    // 1. the product of the numbers of locations
    int64_t count = 1;
    // 2. each component multiplies by its locations
    for (const HybridAutomaton &HA : components_) {
        count *= int64_t(HA.locations().size());
    }
    // 3. the number of tuples
    return count;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
