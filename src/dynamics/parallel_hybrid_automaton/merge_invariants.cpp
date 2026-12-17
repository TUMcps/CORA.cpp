// merge_invariants - the invariant of the joint state of a parallel hybrid automaton
//
// The invariant of each component's location, lifted to the joint state (its states where they
// are, the others free), intersected with the others: a polytope if all are polytopes, else a
// level set of all their equations. CORA also removes the guards of instant transitions from a
// level-set invariant; CORA.cpp fires an instant transition before the flow, so it keeps them.
//
// Raises Error::wrong_value for a location tuple that names no location of each component.
//
// Syntax:
//           inv = PHA.merge_invariants(locations);
//
// Inputs:
//           PHA - a parallel hybrid automaton with N joint states
//           locations - a location tuple
//
// Outputs:
//           inv - the invariant of the joint state, of dimension N
//
// See also: ParallelHybridAutomaton::location_product, merge_flows

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Johann Schoepfer, Niklas Kochdumper, Mark Wetzlinger
// CORA: hybridDynamics/@parallelHybridAutomaton/mergeInvariants.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/global/settings.h"
#include "dynamics/hybrid_automaton/private/priv_regions.h"
#include "dynamics/parallel_hybrid_automaton/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The invariant of the location of component i in the tuple, lifted to the joint state.
Region aux_invariant(const ParallelHybridAutomaton &PHA, const std::vector<int64_t> &locations,
                     std::size_t i) {
    const Location &loc = PHA.components()[i].locations()[std::size_t(locations[i])];
    return priv_region_lift(loc.invariant(), PHA.dim(), PHA.state_binds()[i]);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Region ParallelHybridAutomaton::merge_invariants(const std::vector<int64_t> &locations) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_tuple(*this, locations);
    }

    // 1. the lifted invariant of the first component
    Region inv = aux_invariant(*this, locations, 0);
    // 2. intersected with those of the others
    for (std::size_t i = 1; i < components().size(); ++i) {
        inv = priv_region_intersect(inv, aux_invariant(*this, locations, i));
    }
    // 3. the invariant of the product
    return inv;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
