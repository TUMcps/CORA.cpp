// test_lean_param_steps - the steps at uncertain constant parameters against CORALean
//
// init_reach and post of a linear parametric system with several constant parameters (CORALean's
// LinParamSys.reachConstFloat, theorem reachConstFloat_outer), its step with a constant input that
// shares the parameters (initReachInputDependenceFloat_outer), and of a nonlinear system with
// constant parameters init_reach and post (NonlinParamSys.dynModelFloat_paramStepFloat_outer) and
// linearize (linearizeParamFloat_mem): sets, points and errors bit for bit at nearest.

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@linParamSys/private/priv_dependentHomSol.m
// ORACLE: contDynamics/@linParamSys/private/priv_highOrderMappingMatrix.m
// ORACLE: contDynamics/@linParamSys/initReach.m
// ORACLE: contDynamics/@linParamSys/initReach_inputDependence.m
// ORACLE: contDynamics/@linParamSys/post.m
// ORACLE: contDynamics/@nonlinParamSys/initReach.m
// ORACLE: contDynamics/@nonlinParamSys/linearize.m
// ORACLE: contDynamics/@nonlinParamSys/post.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/nonlin_param_sys/algorithms/param_linearization.h"
#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/mat_zonotope.h"
#include "cora/global/oracle/nonlinear_sys.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::oracle::check;
using test::oracle::Random;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Exprs = std::vector<tensor::Expr>;

/// A number on the wire, exactly.
lean::Wire aux_number(double v) { return lean::Wire(Json(lean::Tensor::encode(v)), ""); }


// Linear systems ----------------------------------------------------------------------------------

/// The orders and the step size of the algorithm as operands.
std::vector<lean::Operand> aux_orders(const alg::LinParamStandard &a) {
    return {{"timeStep", aux_number(a.time_step)},
            {"taylorTerms", a.taylor_terms},
            {"intermediateTerms", a.intermediate_terms},
            {"zonotopeOrder", a.zonotope_order}};
}

/// Three steps with h constant parameters.
void aux_linear(Random &rnd, int64_t n, int64_t h) {
    const std::string name = "linear, n = " + std::to_string(n) + ", h = " + std::to_string(h);
    const Zonotope M = rnd.mat_zonotope(n, n, h);
    const Zonotope A = Zonotope::matrix(M.center() * 0.5, M.generators() * 0.2);
    const Tensor B = rnd.matrix(n, 2), c = rnd.point(n), u_trans = rnd.point(2);
    const Zonotope X0 = rnd.zonotope(n, 3), W = rnd.zonotope(2, 2);
    const Zonotope U = W - W.center();
    alg::LinParamStandard a{.time_step = 0.0625, .taylor_terms = 5, .zonotope_order = 6};
    a.comp_time_point = true;
    const LinParamSys sys(A, B, c);
    // 1. CORALean's steps
    std::vector<lean::Operand> request{{"A", lean::MatZonotope(A)},
                                       {"B", lean::Tensor(B)},
                                       {"c", lean::Tensor(c)},
                                       {"X0", lean::Zonotope(X0)},
                                       {"U", lean::Zonotope(U)},
                                       {"uTrans", lean::Tensor(u_trans)},
                                       {"tFinal", aux_number(3 * a.time_step)}};
    for (const lean::Operand &o : aux_orders(a)) {
        request.push_back(o);
    }
    const lean::Reply r = lean::ask("linParamSys.reachConst", request);
    const auto over = r.get<std::vector<lean::Zonotope>>("timeInterval");
    const auto end = r.get<std::vector<lean::Zonotope>>("timePoint");
    // 2. those of the library, one after the other
    LinParamStep step = sys.init_reach(X0, U, u_trans, a);
    test::check(over.size() == 3 && end.size() == 3, name + ": the number of steps");
    for (std::size_t k = 0; k < over.size() && k < end.size(); ++k) {
        if (k > 0) {
            step = sys.post(step, a);
        }
        const std::string at = name + ", step " + std::to_string(k);
        check(at + " over", step.time_interval, over[k]);
        check(at + " end", *step.time_point, end[k]);
    }
}

/// The step whose constant input shares the parameters, with inputs that miss the origin.
void aux_dependent(Random &rnd, int64_t n, int64_t h) {
    const std::string name = "dependent, n = " + std::to_string(n) + ", h = " + std::to_string(h);
    const Zonotope M = rnd.mat_zonotope(n, n, h);
    const Zonotope A = Zonotope::matrix(M.center() * 0.5, M.generators() * 0.2);
    const Zonotope u = rnd.zonotope(n, h), V = rnd.zonotope(n, 2), R = rnd.zonotope(n, 3);
    const alg::LinParamStandard a{.time_step = 0.125, .taylor_terms = 6, .zonotope_order = 20};
    std::vector<lean::Operand> request{{"A", lean::MatZonotope(A)},
                                       {"uConst", lean::Zonotope(u)},
                                       {"V", lean::Zonotope(V)},
                                       {"R", lean::Zonotope(R)}};
    for (const lean::Operand &o : aux_orders(a)) {
        request.push_back(o);
    }
    const lean::Reply r = lean::ask("linParamSys.initReachInputDependence", request);
    const auto [over, end] = LinParamSys(A).init_reach_input_dependence(R, V, u, a);
    check(name + " over", over, r.get<lean::Zonotope>("timeInterval"));
    check(name + " end", end, r.get<lean::Zonotope>("timePoint"));
}


// Nonlinear systems -------------------------------------------------------------------------------

/// CORALean's step from R with the error of the step before; the sets reduced as post does.
lean::Reply aux_ask(const NonlinParamSys &sys, const Zonotope &R, const std::optional<Zonotope> &U,
                    const Interval &P, const alg::ParamLinearization &a,
                    const std::optional<Tensor> &error) {
    std::vector<lean::Operand> request = lean::NonlinearSys(sys.joint()).system();
    for (const lean::Operand &o :
         std::vector<lean::Operand>{{"q", sys.param_dim()},
                                    {"R", lean::Zonotope(R)},
                                    {"P", lean::Interval(P)},
                                    {"timeStep", aux_number(a.time_step)},
                                    {"taylorTerms", a.taylor_terms},
                                    {"intermediateTerms", a.intermediate_terms},
                                    {"enlarge", aux_number(1.1)},
                                    {"fuel", 100}}) {
        request.push_back(o);
    }
    if (U) {
        request.push_back({"U", lean::Zonotope(*U)});
    }
    if (error) {
        request.push_back({"error", lean::Tensor(error->squeeze(-1))});
        request.push_back({"zonotopeOrder", a.zonotope_order});
    }
    return lean::ask("nonlinParamSys.step", request);
}

/// The linearization that the step from R takes: the point, and the sets of [df/dx f] and df/du.
void aux_linearization(const std::string &name, const NonlinParamSys &sys, const Zonotope &R,
                       const Zonotope &U, const Interval &P, double dt) {
    std::vector<lean::Operand> request = lean::NonlinearSys(sys.joint()).system();
    for (const lean::Operand &o : std::vector<lean::Operand>{{"q", sys.param_dim()},
                                                             {"R", lean::Zonotope(R)},
                                                             {"U", lean::Zonotope(U)},
                                                             {"P", lean::Interval(P)},
                                                             {"timeStep", aux_number(dt)}}) {
        request.push_back(o);
    }
    const lean::Reply r = lean::ask("nonlinParamSys.linearize", request);
    const ParamLinearized L = sys.linearize(R, U, P, dt);
    check(name + ": x*", L.x_star, r.get<lean::Tensor>("xs"));
    // f0 is the last column: generator i of it belongs to generator i of A
    const Tensor center = Tensor::concat({L.A.center(), L.f0.center().expand_dims(-1)}, -1);
    const Tensor generators =
        Tensor::concat({L.A.generators(), L.f0.generators().expand_dims(-1)}, -1);
    check(name + ": A and f0", Zonotope::matrix(center, generators), r.get<lean::MatZonotope>("A"));
    check(name + ": B", L.B, r.get<lean::MatZonotope>("B"));
}

/// Three steps bit for bit: init_reach, then post with the error of the step before.
void aux_nonlinear(const std::string &name, const NonlinParamSys &sys, const Zonotope &R0,
                   const std::optional<Zonotope> &U, const Interval &P, double dt, int order) {
    const alg::ParamLinearization a{.time_step = dt, .zonotope_order = order};
    if (U) {
        aux_linearization(name, sys, R0, *U, P, dt);
    }
    ParamStep step = sys.init_reach(R0, U, P, a);
    lean::Reply r = aux_ask(sys, R0, U, P, a, std::nullopt);
    for (int k = 0; k < 3; ++k) {
        if (k > 0) {
            r = aux_ask(sys, step.time_point, U, P, a, step.error);
            step = sys.post(step, U, P, a);
        }
        const std::string at = name + ", step " + std::to_string(k);
        check(at + " over", step.time_interval, r.get<lean::Zonotope>("timeInterval"));
        check(at + " end", step.time_point, r.get<lean::Zonotope>("timePoint"));
        check(at + " error", step.error.squeeze(-1), r.get<lean::Tensor>("error"));
    }
}

/// The systems: affine and not affine in the parameters, one to three of them, with inputs and
/// without.
void aux_systems(Random &rnd) {
    // Van der Pol with an uncertain coefficient
    const NonlinParamSys vdp(
        [](const Exprs &x, const Exprs &u, const Exprs &p) {
            return Exprs{x[1], p[0] * (1 - x[0] * x[0]) * x[1] - x[0] + u[0]};
        },
        2, 1, 1);
    const Zonotope R = rnd.zonotope(2, 2) * 0.1;
    aux_nonlinear("van der pol", vdp, R + test::vec({1.4, 2.3}), rnd.zonotope(1, 1) * 0.1,
                  Interval(test::vec({0.9}), test::vec({1.1})), 0.02, 20);
    // the parameter squared, no input
    const NonlinParamSys squared(
        [](const Exprs &x, const Exprs &, const Exprs &p) {
            return Exprs{p[0] * p[0] - p[1] * x[0] * x[1], x[0] * p[0] * p[1] - x[1]};
        },
        2, 0, 2);
    aux_nonlinear("squared", squared, R, std::nullopt,
                  Interval(test::vec({1.0, -0.5}), test::vec({1.5, 0.25})), 0.05, 5);
    // predator and prey, three parameters and two inputs
    const NonlinParamSys lotka(
        [](const Exprs &x, const Exprs &u, const Exprs &p) {
            return Exprs{p[0] * x[0] - p[1] * x[0] * x[1] + u[0] * p[2],
                         p[1] * x[0] * x[1] - p[2] * x[1] + u[1] * x[0]};
        },
        2, 2, 3);
    aux_nonlinear("lotka", lotka, R + test::vec({2.0, 1.0}), rnd.zonotope(2, 2) * 0.05,
                  Interval(test::vec({1.0, 0.5, 0.75}), test::vec({1.25, 0.625, 0.875})), 0.03, 8);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("linParamSys.reachConst", [](Random &rnd) {
        aux_linear(rnd, 2, 2);
        aux_linear(rnd, 3, 3);
    });
    test::oracle::run("linParamSys.initReachInputDependence", [](Random &rnd) {
        aux_dependent(rnd, 2, 1);
        aux_dependent(rnd, 2, 3);
        aux_dependent(rnd, 3, 2);
    });
    test::oracle::run("nonlinParamSys.step", aux_systems);
    return test::finish("lean param steps");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
