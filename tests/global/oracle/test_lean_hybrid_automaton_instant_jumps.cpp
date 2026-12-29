// test_lean_hybrid_automaton_instant_jumps - the livelock check of reach against CORALean
//
// Automata whose locations have an instant transition to a random location or none: the branches of
// reach are in the locations of hybridAutomaton.instantJumps, and the last one is not completed
// exactly where the oracle says livelock. A livelock makes instant jumps without end, else no
// location repeats and the analysis goes on in the last (HybridAutomaton.instantJumps_spec).

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: hybridDynamics/@parallelHybridAutomaton/private/priv_checkLivelock.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_standard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/zono_girard.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/linear_sys/algorithms/standard.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/oracle/hybrid_automaton.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using cora::Tensor;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The automaton of x' = 0 whose location i jumps at once to targets[i] (-1: no transition).
HybridAutomaton aux_automaton(const std::vector<int64_t> &targets) {
    const Polytope full = Polytope::inf(1);
    const Tensor I = Tensor::eye(1), zero = Tensor::zeros({1, 1});
    const LinearSys still(zero, zero);
    const LinearReset reset(I, std::nullopt, Tensor({1.0}));
    std::vector<Location> locations;
    for (std::size_t i = 0; i < targets.size(); ++i) {
        std::vector<Transition> transitions;
        if (targets[i] >= 0) {
            transitions.emplace_back(full, reset, targets[i]);
        }
        locations.emplace_back("l" + std::to_string(i), full, transitions, still);
    }
    return HybridAutomaton("h", locations);
}

/// The branches of reach from `start` against the oracle's locations; whether it is a livelock.
bool aux_compare(const std::vector<int64_t> &targets, int64_t start, const std::string &what) {
    // one time step: the instant transitions fire before any time passes
    alg::HybridStandard options;
    options.time_step = {0.5};
    options.flow = {alg::Standard{}};
    options.guard_intersect = alg::ZonoGirard{};
    const Specification safe = Specification::safe_set(Polytope(Tensor({{1.0}}), Tensor({100.0})));
    const HybridReachSet R =
        aux_automaton(targets).reach({.initial_set = Zonotope(Tensor({0.0}), Tensor::eye(1) * 0.1),
                                      .start_location = start,
                                      .t_final = 1.0},
                                     options, {{safe}});
    const auto [locations, livelock] = cora::lean::HybridAutomaton::instant_jumps(targets, start);
    std::vector<int64_t> mine;
    mine.reserve(R.branches.size());
    for (const auto &branch : R.branches) {
        mine.push_back(branch.location);
    }
    test::check(mine == locations, what + ": the locations");
    test::check(!R.branches.empty() && R.branches.back().completed != livelock,
                what + ": the livelock");
    test::check(!livelock || !R.verified, what + ": a livelock is not verified");
    return livelock;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("hybridAutomaton.instantJumps", [](test::oracle::Random &) {
        const cora::lean::DTypeScope dtype("nearest");
        cora::Rng rng(29);
        int livelocks = 0, ends = 0;
        for (int k = 0; k < 60; ++k) {
            const int n = 1 + k % 6;
            std::vector<double> u(std::size_t(n) + 1);
            rng.uniform(u.data(), n + 1, 0.0, 1.0);
            std::vector<int64_t> targets;
            for (int i = 0; i < n; ++i) {
                const double v = u[std::size_t(i)];
                // a quarter of the locations have no instant transition
                targets.push_back(v < 0.25 ? -1 : int64_t((v - 0.25) / 0.75 * n));
            }
            const auto start = int64_t(u.back() * n);
            (aux_compare(targets, start, "automaton " + std::to_string(k)) ? livelocks : ends) += 1;
        }
        test::check(livelocks > 0 && ends > 0, "both outcomes");
        // the longest chain and the longest cycle
        aux_compare({1, 2, 3, -1}, 0, "a chain");
        aux_compare({1, 2, 3, 0}, 2, "a cycle");
        aux_compare({0}, 0, "a self-loop");
    });
    return test::finish("lean instant jumps");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
