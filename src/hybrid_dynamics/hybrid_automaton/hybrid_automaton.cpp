// hybrid_automaton - the constructor of a hybrid automaton
//
//           x' = f_l(x, u) in location l while x in inv_l;   x+ = reset(x) when x in a guard
//
// The constructor checks that the locations share the number of states and that every transition
// targets one of them. Error::wrong_input_in_constructor is raised for no location, for a location
// with another number of states than the first, and for a target without a location (with input
// checks on).
//
// Syntax:
//           HybridAutomaton HA(name, locations);
//
// Inputs:
//           name - the name of the automaton, any string
//           locations - its locations, numbered from 0 in this order; they share the number of
//             states, and every transition targets one of them
//
// Outputs:
//           HA - the hybrid automaton of these locations
//
// See also: hybrid_automaton.h, reach.cpp

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   ---
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: hybridDynamics/@hybridAutomaton/hybridAutomaton.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/hybrid_dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/hybrid_dynamics/location/location.h"
#include "cora/hybrid_dynamics/transition/transition.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of HybridAutomaton::HybridAutomaton are wrong.
void aux_check_inputs(const std::vector<Location> &locations_) {
    if (!(!locations_.empty())) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("HybridAutomaton: give at least one location"));
    }
    // the locations share the state, and every target is one of them
    const int64_t n = locations_.front().dim(), count = int64_t(locations_.size());
    for (const Location &loc : locations_) {
        if (!(loc.dim() == n)) {
            CORA_FAIL(Error::wrong_input_in_constructor,
                      "HybridAutomaton: the location " + loc.name() + " has " +
                          std::to_string(loc.dim()) + " states, the first " + std::to_string(n));
        }
        for (const Transition &t : loc.transitions()) {
            if (!(t.target() < count)) {
                CORA_FAIL(Error::wrong_input_in_constructor,
                          "HybridAutomaton: a transition of " + loc.name() +
                              " targets the location " + std::to_string(t.target()) +
                              ", but there are " + std::to_string(count));
            }
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

HybridAutomaton::HybridAutomaton(std::string name, std::vector<Location> locations)
    : name_(std::move(name)), locations_(std::move(locations)) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(locations_);
    }
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
