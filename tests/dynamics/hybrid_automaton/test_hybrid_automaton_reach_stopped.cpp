// test_hybrid_automaton_reach_stopped - verdicts where a run jumps at once or stops early
//
// An instant transition (the guard the whole space) holds the set of its location at one time
// alone, and a cycle of them ends the analysis: neither may leave a specification verified that
// the set violates or that the rest of the run has not been checked against.

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_standard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/zono_girard.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/linear_sys/algorithms/standard.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "cora/specification/stl.h"
#include "testing.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether x <= 5 is verified for the runs from x0 of the locations "a" and "b" of x' = 0, "a"
/// with an instant jump x -> x + by to `target`.
bool aux_verified(double x0, double by, int64_t target) {
    const Polytope full = Polytope::inf(1);
    const Tensor I = Tensor::eye(1), zero = Tensor::zeros({1, 1});
    const LinearSys still(zero, zero);
    const LinearReset reset(I, std::nullopt, Tensor({by}));
    const HybridAutomaton HA("h", {Location("a", full, {Transition(full, reset, target)}, still),
                                   Location("b", full, {}, still)});
    alg::HybridStandard options;
    options.time_step = {0.5};
    options.flow = {alg::Standard{}};
    options.guard_intersect = alg::ZonoGirard{};
    const Specification safe = Specification::safe_set(Polytope(Tensor({{1.0}}), Tensor({5.0})));
    return HA
        .reach({.initial_set = Zonotope(Tensor({x0}), I * 0.1), .t_final = 1.0}, options, {{safe}})
        .verified;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    // 1. a jump from a safe set to a safe set
    test::check(aux_verified(0.0, 1.0, 1), "an instant jump between safe sets");
    // 2. a violation at the time of the jump, which leaves the unsafe states
    test::check(!aux_verified(10.0, -10.0, 1), "an unsafe set before an instant jump");
    // 3. a livelock: x counts up at one time, past every bound
    test::check(!aux_verified(0.0, 1.0, 0), "a livelock");

    // 4. a formula that reads past the end of a stopped run is not verified
    const Zonotope X(Tensor({0.0}), Tensor::eye(1) * 0.1);
    ReachSet<Zonotope> R;
    R.time_interval = {X, X};
    R.time_point = {X, X, X};
    R.time_step = 0.5;
    R.completed = false;
    const Stl phi = Stl::in(StlExpr::variables("x", 1), Polytope(Tensor({{1.0}}), Tensor({5.0})))
                        .globally(StlInterval(0, 2));
    test::check(test::throws([&] { phi.model_check_reach_set(R, "rtl"); }), "stl rtl");
    test::check(test::throws([&] { phi.model_check_reach_set(R, "signals"); }), "stl signals");
    test::check(!phi.model_check_reach_set(R, "incremental"), "stl incremental");
    return test::finish("hybrid automaton reach stopped");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
