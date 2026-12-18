// test_nonlinear_sys_verify - verify of nonlinearSys: an STL formula on the reachable set
//
// A damped pendulum from a small box: "the angle stays below 1 over [0, 1]" holds, "the angle
// stays below 0.3" does not (it starts above); a formula that holds is satisfied by sampled
// runs; the methods "rtl" and "signals" agree; an unknown method is refused.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: contDynamics/@contDynamics/verify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/stl.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;
using namespace cora::tensor;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A damped pendulum.
NonlinearSys pendulum() {
    return NonlinearSys(
        [](const std::vector<Expr> &x) { return std::vector<Expr>{x[1], -sin(x[0]) - 0.5 * x[1]}; },
        2);
}

/// The problem: a small box around (0.5, 0) over one time unit.
ReachProblem<> problem() {
    return {.initial_set = Zonotope(Tensor({0.5, 0.0}), Tensor({{0.02, 0.0}, {0.0, 0.02}})),
            .t_final = 1.0};
}

/// The verdicts of formulas that hold and that fail.
void verdicts(const std::string &b) {
    const auto x = StlExpr::variables("x", 2);
    const alg::Linearization lin{.time_step = 0.05};
    const Stl below = (x[0] < 1.0).globally(StlInterval(0, 1));
    const Stl small = (x[0] < 0.3).globally(StlInterval(0, 1));
    check(pendulum().verify(problem(), below, lin), b + ": the angle stays below 1");
    check(!pendulum().verify(problem(), small, lin), b + ": the angle does not stay below 0.3");
    check(pendulum().verify(problem(), below, lin, "signals"), b + ": signals agree");
    // runs from the initial set satisfy the formula that holds
    Rng rng(7);
    const Trajectory T =
        pendulum().simulate_random(problem(), alg::RungeKutta4{.time_step = 0.05}, 20, rng);
    bool all = true;
    for (const Tensor &p : T.points()) {
        all = all && p.slice(1, 0, 1).max().item() < 1.0;
    }
    check(all, b + ": the runs satisfy it");
}

/// An unknown method is refused; with the checks off a valid call still decides.
void refusals() {
    const auto x = StlExpr::variables("x", 2);
    const Stl below = (x[0] < 1.0).globally(StlInterval(0, 1));
    const alg::Linearization lin{.time_step = 0.05};
    check(test::raises([&] { (void)pendulum().verify(problem(), below, lin, "exact"); },
                       Error::wrong_value),
          "an unknown method");
    ChecksScope off(false);
    check(pendulum().verify(problem(), below, lin), "the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { verdicts(b); });
    refusals();
    return test::finish("nonlinearSys verify");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
