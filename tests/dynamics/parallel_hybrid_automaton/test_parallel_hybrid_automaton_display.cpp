// test_parallel_hybrid_automaton_display - display of parallel hybrid automata
//
// The components and the sources of their inputs.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: hybridDynamics/@parallelHybridAutomaton/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/input_bind.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/global/display.h"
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
    const std::string shown = display(automaton("p", 2, 1));
    check(shown.find("component 1") != std::string::npos &&
              shown.find("inputs of 0") != std::string::npos,
          "parallel: display shows the components and their inputs");
    check(test::raises([] { automaton("p", 0, 1); }, Error::wrong_input_in_constructor),
          "parallel: at least one component");
    ChecksScope off(false);
    check(!display(automaton("p", 1, 1)).empty(), "display with the checks off");
    return test::finish("parallel display");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
