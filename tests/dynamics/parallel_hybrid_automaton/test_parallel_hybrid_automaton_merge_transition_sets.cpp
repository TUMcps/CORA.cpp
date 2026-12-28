// test_parallel_hybrid_automaton_merge_transition_sets - the transitions of a location tuple
//
// A jump on a label needs every component that knows the label: the guards intersected, each
// component to its own target. Without one of them the label does not jump.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Johann Schoepfer, Niklas Kochdumper, Mark Wetzlinger, Maximilian Perschl
// CORA: hybridDynamics/@parallelHybridAutomaton/mergeTransitionSets.m
// CORA: hybridDynamics/@parallelHybridAutomaton/private/priv_labelOccurrences.m
// CORA: hybridDynamics/@parallelHybridAutomaton/private/priv_gatherTransitions.m
// PROPERTY: hybridDynamics/@parallelHybridAutomaton/mergeTransitionSets.m
// PROPERTY: hybridDynamics/@parallelHybridAutomaton/private/priv_gatherTransitions.m
// PROPERTY: hybridDynamics/@parallelHybridAutomaton/private/priv_labelOccurrences.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "parallel_hybrid_automaton_testing.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Labels jump together.
void labels_jump_together() {
    const LinearReset id(Tensor::eye(1));
    const Polytope all = Polytope::inf(1);
    const HybridAutomaton A("A",
                            {Location("a0", all, {Transition(test::half({-1}, -1), id, 1, "s")},
                                      LinearSys(test::m1(0))),
                             Location("a1", all, {}, LinearSys(test::m1(0)))});
    const HybridAutomaton B("B", {Location("b0", all, {Transition(test::half({1}, 0), id, 1, "s")},
                                           LinearSys(test::m1(0))),
                                  Location("b1", all, {}, LinearSys(test::m1(0)))});
    const ParallelHybridAutomaton P("p", {A, B}, {{}, {}});
    const std::vector<Transition> t = P.merge_transition_sets({0, 0});
    check(t.size() == 1 && t[0].label() == "s" && t[0].target() == P.location_index({1, 1}),
          "mergeTransitionSets: one joint jump to both targets");
    const Polytope &g = std::get<Polytope>(t[0].guard());
    check(bool(g.contains(vec({1.5, -1.0}))) && !bool(g.contains(vec({0.5, -1.0}))) &&
              !bool(g.contains(vec({1.5, 1.0}))),
          "mergeTransitionSets: the guards intersected");
    Rng rng(4);
    bool same = true;
    // random points: in the joint guard iff each block is in its guard (x >= 1, y <= 0)
    for (int k = 0; k < 50; ++k) {
        const std::vector<double> x = rng.uniform(2, -2.0, 3.0);
        same = same && bool(g.contains(vec({x[0], x[1]}))) == (x[0] >= 1 && x[1] <= 0);
    }
    check(same, "mergeTransitionSets: random points in the joint guard iff in both");
    check(P.merge_transition_sets({0, 1}).empty(),
          "priv_gatherTransitions: no jump without every component that knows the label");
}


/// A tuple out of range is refused; with the checks off a valid one gives the same.
void checks() {
    const ParallelHybridAutomaton P = test::thermostats();
    check(test::raises([&] { (void)P.merge_transition_sets({0, 5}); }, Error::wrong_value),
          "mergeTransitionSets: a tuple out of range");
    ChecksScope off(false);
    check(P.merge_transition_sets({0, 0}).size() == 2,
          "mergeTransitionSets: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    labels_jump_together();
    checks();
    return test::finish("parallel hybrid automaton: mergeTransitionSets");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
