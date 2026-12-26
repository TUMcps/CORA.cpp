// test_specification_vacuous - no verdict where nothing was checked
//
// A window that no set of a reach set meets, a run that stopped before its end, a time that is
// NaN, a branch of one instant or a trace with NaN: none of them may answer that a specification
// holds.

// Authors:       Claude Sonnet 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's checks answer true in these cases

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "cora/specification/stl.h"
#include "testing.h"

#include <cstdint>
#include <limits>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

/// The half-plane x1 <= 0.5.
Polytope low() { return Polytope(Tensor({{1.0, 0.0}}), Tensor({0.5})); }

/// The box of radius 0.1 around (x, 0).
Zonotope around(double x) { return Zonotope(Tensor({x, 0.0}), Tensor::eye(2) * 0.1); }

/// A branch of `steps` steps of 0.5 from the time t0 that stays at (x, 0); 0 steps: one instant.
ReachSet<Zonotope> branch(double x, double t0, int steps, int64_t parent) {
    ReachSet<Zonotope> R;
    R.time_step = 0.5;
    R.time = {t0};
    R.time_point = {around(x)};
    for (int k = 0; k < steps; ++k) {
        R.time_interval.push_back(around(x));
        R.time_point.push_back(around(x));
        R.time.push_back(t0 + 0.5 * (k + 1));
    }
    R.parent = parent;
    return R;
}

void reach_sets() {
    const Specification safe = Specification::safe_set(low());
    // time points alone, at 0 and 1: a window between them holds none
    ReachSet<Zonotope> points;
    points.time_point = {around(0), around(0)};
    points.time = {0.0, 1.0};
    check(!safe.with_time(0.4, 0.6).check(points) && safe.with_time(0.0, 0.6).check(points),
          "check: a window between the time points is not verified");
    // a run of [0, 1] that stopped there
    ReachSet<Zonotope> stopped = branch(0, 0, 2, -1);
    stopped.completed = false;
    check(!safe.check(stopped) && !safe.with_time(0.5, 2.0).check(stopped) &&
              safe.with_time(0.0, 1.0).check(stopped),
          "check: a stopped run is verified only for a window it covers");
}

void nan_times() {
    const Specification timed = Specification::safe_set(low()).with_time(0.0, 1.0);
    const Tensor x({{10.0, 0.0}});
    check(test::raises([&] { timed.check_points(x, {kNaN}); }, Error::wrong_value),
          "check_points: a NaN time raises");
    check(test::raises([&] { robustness(timed, x, {kNaN}); }, Error::wrong_value),
          "robustness: a NaN time raises");
}

void instants() {
    const StlExpr x1 = StlExpr::variables("x", 2)[0];
    const Stl always = Stl::compare(StlCmp::lt, x1, StlExpr(0.5)).globally(StlInterval(0, 2));
    // a run, the branch of one instant after it, and the run after the jump
    const auto holds = [&](const std::vector<ReachSet<Zonotope>> &R) {
        return always.model_check_reach_set(R, "signals");
    };
    check(holds({branch(0, 0, 1, -1), branch(0, 0.5, 0, 0), branch(0, 0.5, 3, 1)}),
          "signals: an instant jump between safe sets");
    check(!holds({branch(0, 0, 1, -1), branch(10, 0.5, 0, 0), branch(0, 0.5, 3, 1)}),
          "signals: an unsafe set at one instant is read");
    check(!holds({branch(10, 0, 0, -1), branch(0, 0, 4, 0)}),
          "signals: an unsafe initial set that jumps at once is read");
}

void traces() {
    const Stl over = Stl::compare(StlCmp::gt, StlExpr::variables("x", 1)[0], StlExpr(1.0));
    const Tensor zero({{0.0}, {0.0}}), nan({{kNaN}, {kNaN}});
    check(test::raises([&] { over.not_().model_check_trace(nan, {0.0, 1.0}); },
                       Error::reach_set_explosion),
          "trace: NaN is not (x <= 1)");
    check(over.not_().globally(StlInterval(0, 1)).model_check_trace(zero, {0.0, 1.0}),
          "trace: a covered window is decided");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    // 1. reach sets, times and instants
    reach_sets();
    nan_times();
    instants();
    // 2. traces
    traces();
    return test::finish("specification vacuous");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
