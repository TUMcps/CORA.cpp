// location_product - the location of a location tuple of a parallel hybrid automaton
//
// The location of the joint state: the merged invariant, the merged transitions (their targets
// location indices) and the merged flow, named by the names of the locations of the components.
// reach and simulate build it when they first reach the tuple.
//
// Raises Error::not_supported for a linear parametric flow; Error::wrong_value for a location tuple
// that names no location of each component.
//
// Syntax:
//           loc = PHA.location_product(locations);
//
// Inputs:
//           PHA - a parallel hybrid automaton
//           locations - a location tuple
//
// Outputs:
//           loc - the location of the joint state
//
// See also: merge_flows, merge_invariants, merge_transition_sets

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Johann Schoepfer, Niklas Kochdumper
// CORA: hybridDynamics/@parallelHybridAutomaton/locationProduct.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/global/settings.h"
#include "dynamics/parallel_hybrid_automaton/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The name of the product: those of the locations of the components, joined by " x ".
std::string aux_name(const ParallelHybridAutomaton &PHA, const std::vector<int64_t> &locations) {
    std::string name;
    for (std::size_t i = 0; i < PHA.components().size(); ++i) {
        name += (i == 0 ? "" : " x ") +
                PHA.components()[i].locations()[std::size_t(locations[i])].name();
    }
    return name;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Location ParallelHybridAutomaton::location_product(const std::vector<int64_t> &locations) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_tuple(*this, locations);
    }

    // 1. the merged parts
    MergedFlow flow = merge_flows(locations);
    Region inv = merge_invariants(locations);
    std::vector<Transition> trans = merge_transition_sets(locations);
    // 2. the location of a linear flow
    if (auto *linear = std::get_if<LinearSys>(&flow.flow)) {
        return Location(aux_name(*this, locations), std::move(inv), std::move(trans),
                        std::move(*linear), flow.c);
    }
    // 3. the location of a nonlinear flow
    return Location(aux_name(*this, locations), std::move(inv), std::move(trans),
                    std::get<NonlinearSys>(flow.flow));
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
