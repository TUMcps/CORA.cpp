// priv_gather_transitions - the transitions that jump together on a label in a location tuple
//
// Every component that knows the label must take part: per such component, the transitions of
// its location with the label. If one of them has none, there is no jump on the label here.
//
// Syntax:
//           parts = priv_gather_transitions(PHA, locations, label, occ);
//
// Inputs:
//           PHA - a parallel hybrid automaton
//           locations - a location tuple
//           label - a synchronization label, any string
//           occ - where the labels occur (priv_label_occurrences)
//
// Outputs:
//           parts - per component that knows the label (in the order of occ), its transitions
//             with the label; empty if the jump cannot happen
//
// See also: priv_label_occurrences, ParallelHybridAutomaton::merge_transition_sets

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Maximilian Perschl, Mark Wetzlinger
// CORA: hybridDynamics/@parallelHybridAutomaton/private/priv_gatherTransitions.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "dynamics/parallel_hybrid_automaton/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The transitions of a location with the label.
std::vector<const Transition *> aux_labeled(const Location &loc, const std::string &label) {
    std::vector<const Transition *> mine;
    for (const Transition &t : loc.transitions()) {
        if (t.label() == label) {
            mine.push_back(&t);
        }
    }
    return mine;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<std::vector<const Transition *>>
priv_gather_transitions(const ParallelHybridAutomaton &PHA, const std::vector<int64_t> &locations,
                        const std::string &label, const LabelOccurrences &occurrences) {
    // 1. the transitions per component
    std::vector<std::vector<const Transition *>> parts;
    // 2. each component that knows the label
    for (const int64_t k : occurrences.at(label)) {
        // 2.a the transitions of the label in the location of the component
        const std::size_t at = std::size_t(locations[std::size_t(k)]);
        std::vector<const Transition *> mine =
            aux_labeled(PHA.components()[std::size_t(k)].locations()[at], label);
        // 2.b a component without one blocks the jump
        if (mine.empty()) {
            return {};
        }
        // 2.c else its transitions take part
        parts.push_back(std::move(mine));
    }
    // 3. the transitions of all components
    return parts;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
