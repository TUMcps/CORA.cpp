// test_neur_net_contr_sys_verify_property - the verdicts of verify against sampled closed-loop runs
//
// For the half-space x1 <= c over a range of thresholds, from a zonotope and from a polynomial
// zonotope start, with seeded runs: a verified specification holds along every sampled run
// (the largest x1 of the runs is at most c), a falsified one reports a state that violates it
// before the final time, a threshold above every run by a wide margin is verified, one below every
// run is falsified, and the verdict is monotone in c (verified at c stays verified above it).

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// PROPERTY: contDynamics/@neurNetContrSys/verify.m
// PROPERTY: coracpp/neurNetContrSys/falsify_runs

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "neur_net_contr_sys_fixture.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;
using namespace fixture;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The largest and the smallest of the largest x1 along each run.
std::pair<double, double> extremes_of_runs(const NeurNetContrSys &sys, Rng &rng, double t_final) {
    const Trajectory runs = sys.simulate_random(X0(), U(), t_final, 0.025, 60, 0.5, rng);
    double top = -1e300, bottom = 1e300;
    for (int64_t m = 0; m < runs.num_trajectories(); ++m) {
        double along = -1e300;
        for (int64_t k = 0; k < runs.num_steps(); ++k) {
            along = std::max(along, runs.points_at(k).data()[size_t(m * 2)]);
        }
        top = std::max(top, along);
        bottom = std::min(bottom, along);
    }
    return {top, bottom};
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const NeurNetContrSys sys(plant(), network(), 0.05);
    const double t_final = 0.5;
    Rng sample(35);
    const auto [top, bottom] = extremes_of_runs(sys, sample, t_final);
    check(top > bottom - 1e-9, "the runs have a largest x1");
    for (const bool poly : {false, true}) {
        const std::string who = poly ? "polynomial zonotope" : "zonotope";
        bool previous_verified = false;
        for (const double offset : {-0.6, -0.3, -0.05, 0.02, 0.1, 0.5, 1.5}) {
            const double c = top + offset;
            const Polytope half(Tensor({{1.0, 0.0}}), Tensor::from_data({c}, {1}));
            Rng rng(36);
            const ClosedLoopVerdict v =
                poly ? sys.verify(PolyZonotope(X0()), U(), t_final, options(),
                                  {Specification::safe_set(half)}, 10, rng)
                     : sys.verify(X0(), U(), t_final, options(), {Specification::safe_set(half)},
                                  10, rng);
            // what the verdict says about the sampled runs
            const std::string at = who + ", c = top + " + std::to_string(offset);
            if (v.verdict == Verdict::verified) {
                check(top <= c + 1e-9, at + ": verified, so no sampled run leaves it");
            }
            if (v.verdict == Verdict::falsified) {
                check(v.violating_state.has_value() && v.violating_state->data()[0] > c - 1e-12 &&
                          v.violation_time <= t_final + 1e-12,
                      at + ": falsified with a violating state before the final time");
            }
            // monotone: a weaker specification stays verified
            check(!previous_verified || v.verdict == Verdict::verified,
                  at + ": verified stays verified above");
            previous_verified = previous_verified || v.verdict == Verdict::verified;
            if (offset >= 1.5) {
                check(v.verdict == Verdict::verified, at + ": far above every run it is verified");
            }
        }
        // below every run, every simulation violates
        const Polytope below(Tensor({{1.0, 0.0}}), Tensor::from_data({bottom - 0.2}, {1}));
        Rng rng(37);
        const ClosedLoopVerdict f = poly ? sys.verify(PolyZonotope(X0()), U(), t_final, options(),
                                                      {Specification::safe_set(below)}, 10, rng)
                                         : sys.verify(X0(), U(), t_final, options(),
                                                      {Specification::safe_set(below)}, 10, rng);
        check(f.verdict == Verdict::falsified, who + ": below every run it is falsified");
    }
    return test::finish("neur_net_contr_sys verify property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
