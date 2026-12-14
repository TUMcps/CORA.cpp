// hybrid_automaton_identify - the algorithms of HybridAutomaton.identify, by name
//
// One line per algorithm, the first the default of the operation. The registry of the algorithms
// calls this function once, when it is first used (register_algorithm.h): a file that registered
// itself could be dropped by the linker of a static library. The overload of
// HybridAutomaton.identify that takes the name of an algorithm and its options makes the algorithm
// through the registry, so a name registered later (one's own) works as well.
//
// Syntax:
//           register_hybrid_automaton_identify();
//           sys = HybridAutomaton::identify(trajectories, "name", ...);
//
// See also: cora/dynamics/dynamics/algorithms/register_algorithm.h, hybrid_automaton.h

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA chooses its algorithms by the fixed strings of its options.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/register_algorithm.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_identify.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/options_by_name.h"
#include "dynamics/dynamics/algorithms/built_in.h"

#include <string_view>

namespace cora::dynamics::detail {


// ===========================================  MAIN  =========================================== //

void register_hybrid_automaton_identify() {
    // 1. clustering (the default)
    register_algorithm<alg::HybridIdentify>(&HybridAutomaton::identify, "clustering");
}

} // namespace cora::dynamics::detail

namespace cora::dynamics {

HybridAutomaton HybridAutomaton::identify(const Trajectory &trajectories, std::string_view name,
                                          const Options &options) {
    // 1. result: the operation with the algorithm of the name, built in or one's own
    return call_by_name<op::HybridAutomatonIdentify>(
        name, options, [&](const auto &a) { return identify(trajectories, a); });
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
