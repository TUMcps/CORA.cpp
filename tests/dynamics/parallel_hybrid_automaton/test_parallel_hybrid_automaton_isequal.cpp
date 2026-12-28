// test_parallel_hybrid_automaton_isequal - isequal of parallel hybrid automata
//
// Copies and changed automata.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: hybridDynamics/@parallelHybridAutomaton/isequal.m
// CORA: hybridDynamics/@parallelHybridAutomaton/eq.m
// CORA: hybridDynamics/@parallelHybridAutomaton/ne.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/input_bind.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "testing.h"

#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A parallel automaton of `count` components x' = -x with one jump at x <= bound.
ParallelHybridAutomaton automaton(const std::string &name, int count, double bound) {
    const Polytope guard(Tensor({{1.0}}), Tensor({bound}));
    const Transition jump(guard, LinearReset(Tensor({{1.0}})), 0);
    const HybridAutomaton A("a", {Location("l", guard, {jump}, LinearSys(Tensor({{-1.0}})))});
    return {name, std::vector<HybridAutomaton>(static_cast<std::size_t>(count), A),
            std::vector<std::vector<InputBind>>(static_cast<std::size_t>(count))};
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const ParallelHybridAutomaton P = automaton("p", 1, 1);
    check(P == automaton("q", 1, 1), "parallel: a copy of another name");
    check(P != automaton("p", 1, 2), "parallel: another guard");
    check(P != automaton("p", 2, 1), "parallel: another number of components");
    check(test::raises([&] { (void)P.isequal(P, -1.0); }, Error::wrong_value),
          "parallel: a negative tol");
    ChecksScope off(false);
    check(P.isequal(P), "isequal with the checks off");
    return test::finish("parallel isequal");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
