// hybrid_automaton_identify - the built-in algorithms of HybridAutomaton.identify
//
// One line per algorithm, the first the default of the operation. The registry of the algorithms
// calls this function once, when it is first used (register_algorithm.h): a file that registered
// itself could be dropped by the linker of a static library.
//
// Syntax:
//           register_hybrid_automaton_identify();
//
// See also: cora/cont_dynamics/algorithms/register_algorithm.h, hybrid_automaton.h

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA chooses its algorithms by the fixed strings of its options.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/algorithms/built_in.h"
#include "cora/cont_dynamics/algorithms/hybrid_identify.h"
#include "cora/cont_dynamics/algorithms/register_algorithm.h"
#include "cora/hybrid_dynamics/hybrid_automaton/hybrid_automaton.h"

namespace cora::dynamics::detail {


// ===========================================  MAIN  =========================================== //

void register_hybrid_automaton_identify() {
    // 1. clustering (the default)
    register_algorithm<alg::HybridIdentify>(&HybridAutomaton::identify, "clustering");
}

} // namespace cora::dynamics::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
