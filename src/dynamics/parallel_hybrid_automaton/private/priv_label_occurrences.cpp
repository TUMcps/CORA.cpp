// priv_label_occurrences - where the synchronization labels of a parallel hybrid automaton occur
//
// Per label, the components whose automaton has a transition with that label in any location. A
// transition of the label fires only together with one of each of these components (CORA also
// records the locations and transitions, and warns for a label of one component only).
//
// Syntax:
//           occ = priv_label_occurrences(PHA);
//
// Inputs:
//           PHA - a parallel hybrid automaton
//
// Outputs:
//           occ - per label, the components that know it (sorted)
//
// See also: priv_gather_transitions, ParallelHybridAutomaton::merge_transition_sets

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Maximilian Perschl, Mark Wetzlinger
// CORA: hybridDynamics/@parallelHybridAutomaton/private/priv_labelOccurrences.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "dynamics/parallel_hybrid_automaton/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Adds component i to the entry of every label of its transitions, once.
void aux_add_labels(LabelOccurrences &occ, const HybridAutomaton &component, int64_t i) {
    for (const Location &loc : component.locations()) {
        for (const Transition &t : loc.transitions()) {
            std::vector<int64_t> &comps = occ[t.label()];
            // the component once per label
            if (!t.label().empty() && (comps.empty() || comps.back() != i)) {
                comps.push_back(i);
            }
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

LabelOccurrences priv_label_occurrences(const ParallelHybridAutomaton &PHA) {
    // 1. the components of each label
    LabelOccurrences occ;
    // 2. the labels of every component
    for (std::size_t i = 0; i < PHA.components().size(); ++i) {
        aux_add_labels(occ, PHA.components()[i], int64_t(i));
    }
    // 3. no entry for the transitions without label
    occ.erase("");
    return occ;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
