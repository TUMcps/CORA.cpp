// test_lean_nonlinear_sys_overflow - a step whose range overflows ends without a set in both
//
// The oracle gives no set for the system of overflow_testing.h, by the region step, the loop and
// the polynomial step: the NaN end of a range stays in its maximum, so no bound holds. CORA.cpp
// refuses the same steps, and no verdict comes from such a run, on the lean and the eigen backend.

// Authors:       Claude Opus 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/oracle/nonlinear_sys.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlinear_sys/overflow_testing.h"
#include "oracle_testing.h"
#include "testing.h"

#include <optional>
#include <string>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
namespace oracle = test::oracle;
using test::overflow::kStep, test::overflow::start, test::overflow::witness;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The steps of alg lin: no set from the oracle, none here.
void linear_steps() {
    const NonlinearSys sys = witness();
    const lean::NonlinearSys theirs(sys);
    for (const alg::LinearStep step : {alg::LinearStep::coralean, alg::LinearStep::closed_form}) {
        for (const alg::ErrorBound bound : {alg::ErrorBound::region, alg::ErrorBound::loop}) {
            const bool loop = bound == alg::ErrorBound::loop;
            // the oracle's loop with the closed form takes a minute on numbers of this size
            if (loop && step == alg::LinearStep::closed_form) {
                continue;
            }
            alg::Linearization lin{.time_step = kStep, .taylor_terms = 4, .zonotope_order = 50};
            lin.linear_step = step;
            lin.error_bound = bound;
            const std::string name = std::string(loop ? "loop" : "region") +
                                     (step == alg::LinearStep::coralean ? "" : ", closed form");
            test::check(
                !theirs.lin_reach(std::nullopt, lean::Zonotope(start()), lin, std::nullopt, loop),
                name + ": the oracle gives no set");
            test::check(test::throws([&] { sys.init_reach(start(), std::nullopt, lin); }),
                        name + ": the step fails as the oracle's does");
        }
    }
}

/// The polynomial zonotope step of alg lin.
void poly_step() {
    const NonlinearSys sys = witness();
    const alg::Linearization lin{.time_step = kStep, .taylor_terms = 4, .zonotope_order = 100000};
    const PolyZonotope R(start());
    test::check(!lean::NonlinearSys(sys).lin_reach_poly(std::nullopt, lean::PolyZonotope(R), lin,
                                                        std::nullopt, false),
                "polynomial zonotope: the oracle gives no set");
    test::check(test::throws([&] { sys.init_reach(R, std::nullopt, lin); }),
                "polynomial zonotope: the step fails as the oracle's does");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("nonlinearSys.linReach", [&](oracle::Random &) {
        linear_steps();
        test::overflow::all_are_refused("");
    });
    oracle::run("nonlinearSys.linReachPoly", [&](oracle::Random &) { poly_step(); });
    return test::finish("lean nonlinearSys overflow");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
