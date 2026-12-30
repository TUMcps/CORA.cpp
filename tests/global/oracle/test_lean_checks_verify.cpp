// test_lean_checks_verify - the verdicts of verify on nonlinear systems
//
// NonlinearSys::verify answers from CORA.cpp's reachable sets. The oracle computes the sets of
// CORALean's proven steps for the same problem and accepts the verdict `true` of an invariant if
// all of them satisfy it; on a bound that does not hold both say no.

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@contDynamics/verify.m [checked]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "check_testing.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/stl.h"
#include "oracle_testing.h"
#include "simulate_check_testing.h"
#include "testing.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::sets;
using namespace cora::specification;
using tensor::Expr;
namespace oracle = test::oracle;
using namespace test::oracle::check_answer;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A damped pendulum.
std::vector<Expr> aux_field(const std::vector<Expr> &x) { return {x[1], -sin(x[0]) - 0.5 * x[1]}; }

/// verify of globally x1 < bound against the check of the proven sets.
void aux_verdict(const NonlinearSys &sys, double bound) {
    const Zonotope X0(Tensor({0.5, 0.0}), Tensor({{0.02, 0.0}, {0.0, 0.02}}));
    const auto x = StlExpr::variables("x", 2);
    const Stl below = (x[0] < bound).globally(StlInterval(0, 1));
    // the verdict of CORA.cpp
    const bool verified = sys.verify({.initial_set = X0, .t_final = 1.0}, below,
                                     alg::Linearization{.time_step = 1.0 / 16});
    // the same problem for the oracle, with the row of the bound
    const std::vector<Expr> f = aux_field({Expr::var(0), Expr::var(1)});
    const Json request =
        Json::object()
            .set("n", Json(int64_t{2}))
            .set("m", Json(int64_t{0}))
            .set("f", field_trees(f, 2))
            .set("p", Json(int64_t{10}))
            .set("taylorTerms", Json(int64_t{3}))
            .set("zonotopeOrder", Json(int64_t{5}))
            .set("timeStep", num(1.0 / 16))
            .set("steps", Json(int64_t{16}))
            // the sets as centers and rows of generators, the invariant as one row
            .set("c", vec(X0.center()))
            .set("G", rows(X0.generators()))
            .set("uc", vec(std::vector<double>{}))
            .set("uG", Json::array())
            .set("C", cora::lean::wire_rows(std::vector<std::vector<double>>{{1, 0}}))
            .set("d", vec(std::vector<double>{bound}));
    const std::string what = "verify x1 < " + std::to_string(bound);
    if (verified) {
        holds(what, "global.checkInvariant", request);
    } else {
        refused(what, "global.checkInvariant", request);
    }
    test::check(verified == (bound > 0.6), what + ": the verdict of verify");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("global.checkInvariant")) {
        return test::finish("lean checks of verdicts");
    }
    oracle::run("global.checkInvariant", [](oracle::Random &) {
        const NonlinearSys sys(aux_field, 2);
        aux_verdict(sys, 1.0);
        aux_verdict(sys, 0.3);
    });
    return test::finish("lean checks of verdicts");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
