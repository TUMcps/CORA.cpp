// test_lean_checks_guard - the guard intersections that compute no intersection
//
// pancake and hyperplane_map take the start set of a crossing to the hyperplane guard, without a
// proof. The oracle computes the sets of CORALean's proven steps of the flow and accepts the set on
// the guard if every state of them on the hyperplane is within the tolerance of it.

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: hybridDynamics/@location/guardIntersect_hyperplaneMap.m [checked]
// ORACLE: hybridDynamics/@location/guardIntersect_pancake.m [checked]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "check_testing.h"
#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hyperplane_map.h"
#include "cora/dynamics/hybrid_automaton/algorithms/pancake.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "simulate_check_testing.h"
#include "testing.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::sets;
using tensor::Expr;
namespace oracle = test::oracle;
using namespace test::oracle::check_answer;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Field = std::vector<Expr> (*)(const std::vector<Expr> &, const std::vector<Expr> &);

/// x' = (1, 1/2).
std::vector<Expr> aux_straight(const std::vector<Expr> &, const std::vector<Expr> &) {
    return {Expr(1.0), Expr(0.5)};
}

/// x1' = 1 + x2^2 / 4 + u, x2' = -x1 x2.
std::vector<Expr> aux_curved(const std::vector<Expr> &x, const std::vector<Expr> &u) {
    return {1.0 + 0.25 * x[1] * x[1] + u[0], -1.0 * x[0] * x[1]};
}

/// A flow up to the guard x1 = level.
struct Crossing {
    std::string name;
    Field f;
    int64_t m; ///< inputs
    Zonotope X0;
    std::vector<Zonotope> U; ///< the input set, none or one
    double level;
    double dt;     ///< the step of the oracle's reach
    int64_t steps; ///< steps of the oracle's reach, past the last crossing
};

/// The set that enters the location behind the guard.
Zonotope aux_entered(const Crossing &c, const alg::GuardIntersect &method) {
    const Polytope inside(Tensor({{1.0, 0.0}}), Tensor({c.level}));
    const Polytope guard(Tensor::zeros({0, 2}), Tensor::zeros({0}), Tensor({{1.0, 0.0}}),
                         Tensor({c.level}));
    const LinearReset stay(Tensor({{1.0, 0.0}, {0.0, 1.0}}));
    const Location before("before", inside, {Transition(guard, stay, 1)},
                          NonlinearSys(c.f, 2, c.m));
    const Location after("after", Polytope(Tensor({{0.0, 0.0}}), Tensor({1.0})), {},
                         LinearSys(Tensor({{0.0, 0.0}, {0.0, 0.0}}), Tensor({{0.0}, {0.0}})));
    const HybridReachSet R =
        HybridAutomaton("crossing", {before, after})
            .reach({.initial_set = c.X0, .t_final = 3, .input_set = c.U},
                   alg::HybridStandard{.time_step = {0.02}, .guard_intersect = method});
    return R.branches.at(1).time_point.front().as<Zonotope>();
}

/// The request of global.checkGuardReach for the set S.
Json aux_request(const Crossing &c, const Tensor &center, const Tensor &G) {
    std::vector<Expr> x{Expr::var(0), Expr::var(1)}, u;
    for (int64_t i = 0; i < c.m; ++i) {
        u.push_back(Expr::var(int(2 + i)));
    }
    return Json::object()
        .set("n", Json(int64_t{2}))
        .set("m", Json(c.m))
        .set("f", field_trees(c.f(x, u), 2))
        .set("p", Json(int64_t{10}))
        .set("taylorTerms", Json(int64_t{3}))
        .set("zonotopeOrder", Json(int64_t{5}))
        .set("timeStep", num(c.dt))
        .set("steps", Json(c.steps))
        .set("c", vec(c.X0.center()))
        .set("G", rows(c.X0.generators()))
        .set("uc", c.U.empty() ? vec(std::vector<double>{}) : vec(c.U.front().center()))
        .set("uG", c.U.empty() ? Json::array() : rows(c.U.front().generators()))
        // the guard and the claimed set on it
        .set("a", vec(std::vector<double>{1, 0}))
        .set("d", num(c.level))
        .set("cS", vec(center))
        .set("GS", rows(G))
        .set("tol", num(1e-3));
}

/// The set of each method holds the proven states on the guard; a smaller and a moved one do not.
void aux_crossing(const Crossing &c) {
    for (const auto &[name, method] : std::vector<std::pair<std::string, alg::GuardIntersect>>{
             {"hyperplane_map", alg::HyperplaneMap{.guard_order = 5}},
             {"pancake", alg::Pancake{}}}) {
        const std::string what = c.name + ", " + name;
        const Zonotope S = aux_entered(c, method);
        holds(what, "global.checkGuardReach", aux_request(c, S.center(), S.generators()));
        refused(what + ", a tenth of the set", "global.checkGuardReach",
                aux_request(c, S.center(), S.generators() * 0.1));
        refused(what + ", the set moved along the guard", "global.checkGuardReach",
                aux_request(c, S.center() + Tensor({0.0, 1.0}), S.generators()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("global.checkGuardReach")) {
        return test::finish("lean checks of guard sets");
    }
    oracle::run("global.checkGuardReach", [](oracle::Random &) {
        // a flow whose crossing is exact, then a nonlinear one with an input set
        aux_crossing({"constant speed",
                      aux_straight,
                      0,
                      Zonotope(Tensor({0.0, 0.0}), Tensor({{0.25, 0.0}, {0.0, 0.125}})),
                      {},
                      2.0,
                      1.0 / 8,
                      20});
        aux_crossing({"curved flow with an input",
                      aux_curved,
                      1,
                      Zonotope(Tensor({0.0, 1.0}), Tensor({{0.05, 0.0}, {0.0, 0.05}})),
                      {Zonotope(Tensor({0.0}), Tensor({{0.02}}))},
                      1.0,
                      1.0 / 32,
                      40});
    });
    return test::finish("lean checks of guard sets");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
