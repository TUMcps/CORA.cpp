// test_parallel_hybrid_automaton - ParallelHybridAutomaton: the constructor and the numbering
//
// The thermostats have the sizes of their components and the states one block after the other;
// wrong binds are refused.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Johann Schoepfer, Niklas Kochdumper, Mark Wetzlinger, Maximilian Perschl
// CORA: hybridDynamics/@parallelHybridAutomaton/parallelHybridAutomaton.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/input_bind.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/global/error.h"
#include "parallel_hybrid_automaton_testing.h"
#include "testing.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The sizes and the blocks of the states.
void sizes() {
    const ParallelHybridAutomaton P = test::thermostats();
    check(P.dim() == 2 && P.input_dim() == 1 && P.number_of_locations() == 4,
          "parallelHybridAutomaton: the sizes");
    check(P.state_binds() == std::vector<std::vector<int64_t>>{{0}, {1}} &&
              P.name() == "thermostats",
          "parallelHybridAutomaton: the states one block after the other");
}

/// Wrong binds are refused.
void refused() {
    const ParallelHybridAutomaton P = test::thermostats();
    const HybridAutomaton A = P.components()[0];
    check(test::raises([&] { ParallelHybridAutomaton("p", {A}, {}); },
                       Error::wrong_input_in_constructor),
          "parallelHybridAutomaton: one list of binds per component");
    check(test::raises([&] { ParallelHybridAutomaton("p", {A}, {{}}); },
                       Error::wrong_input_in_constructor),
          "parallelHybridAutomaton: one bind per input");
    check(test::raises([&] { ParallelHybridAutomaton("p", {A}, {{InputBind{0, 0}}}); },
                       Error::wrong_input_in_constructor),
          "parallelHybridAutomaton: a component does not read itself");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    sizes();
    refused();
    return test::finish("parallel hybrid automaton");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
