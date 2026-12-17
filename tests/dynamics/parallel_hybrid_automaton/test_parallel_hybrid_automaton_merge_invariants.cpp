// test_parallel_hybrid_automaton_merge_invariants - the invariant of a location tuple
//
// The invariants of the components, lifted to the joint state, intersected.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Johann Schoepfer, Niklas Kochdumper, Mark Wetzlinger, Maximilian Perschl
// CORA: hybridDynamics/@parallelHybridAutomaton/mergeInvariants.m
// PROPERTY: hybridDynamics/@parallelHybridAutomaton/mergeInvariants.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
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

/// The lifted invariants intersected.
void lifted_and_intersected() {
    const HybridAutomaton H1(
        "H1", {Location("l", test::half({1, 1}, 0), {}, LinearSys(Tensor::zeros({2, 2})))});
    const HybridAutomaton H2(
        "H2", {Location("l", test::half({1, 1, 1}, 1), {}, LinearSys(Tensor::zeros({3, 3})))});
    const ParallelHybridAutomaton P("p", {H1, H2}, {{}, {}});
    const Polytope inv = std::get<Polytope>(P.merge_invariants({0, 0}));
    check(bool(inv.contains(vec({-1, 0, 0, 0, 0}))) && !bool(inv.contains(vec({1, 0, 0, 0, 0}))) &&
              !bool(inv.contains(vec({-1, 0, 1, 1, 0}))),
          "mergeInvariants: the lifted invariants intersected");
    Rng rng(4);
    bool same = true;
    // random points: inside iff both blocks are inside their invariants
    for (int k = 0; k < 50; ++k) {
        const std::vector<double> x = rng.uniform(5, -1.0, 1.0);
        const bool both = x[0] + x[1] <= 0 && x[2] + x[3] + x[4] <= 1;
        same = same && bool(inv.contains(vec({x[0], x[1], x[2], x[3], x[4]}))) == both;
    }
    check(same, "mergeInvariants: random points inside iff in both invariants");
}


/// A tuple of another length is refused; with the checks off a valid one gives the same.
void checks() {
    const ParallelHybridAutomaton P = test::thermostats();
    check(test::raises([&] { (void)P.merge_invariants({0}); }, Error::wrong_value),
          "mergeInvariants: a tuple of another length");
    ChecksScope off(false);
    check(bool(std::get<Polytope>(P.merge_invariants({0, 0})).contains(vec({1.5, 2.0}))),
          "mergeInvariants: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    lifted_and_intersected();
    checks();
    return test::finish("parallel hybrid automaton: mergeInvariants");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
