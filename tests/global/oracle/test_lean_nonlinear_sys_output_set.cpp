// test_lean_nonlinear_sys_output_set - the outputs of a nonlinear output equation over sets
//
// priv_equation_set at the order 2 (the output_set of NonlinParamSys, NonlinearSysDT and
// NonlinDASys) and NonlinDASys::output_set against CORALean's NonlinearSys.outputSetFloat
// (nonlinearSys.outputSet), bit for bit at nearest: the linear part at the centers, the Lagrange
// remainder of the Hessians over the boxes, the zero generators dropped. Outputs with sums,
// products, sin, cos, exp and a constant row, with inputs and without; for a differential-algebraic
// system the algebraic variables are states of the equation.

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@contDynamics/outputSet.m
// ORACLE: contDynamics/@nonlinDASys/outputSet.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlinear_sys/private/priv.h"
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
using namespace cora::tensor;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vars = std::vector<Expr>;

/// The outputs g(x, u) of r = 3 rows: nonlinear in the states and inputs, and a constant one.
Vars aux_outputs(const Vars &x, const Vars &u) {
    const Expr &a = x[0];
    const Expr &b = x[x.size() - 1];
    const Expr v = u.empty() ? Expr(1.0) : u[0];
    return {a * b + sin(v), exp(a * 0.25) * cos(b) - v * v, Expr(0.5)};
}

/// The oracle's output set for the trees of the equation g(x, u).
lean::Zonotope aux_theirs(const NonlinearSys &g, const Zonotope &R, const Zonotope &U) {
    const int64_t n = g.dim();
    Json trees = Json::array();
    for (const Expr &e : g.expressions()) {
        trees.push(
            Json::parse(e.to_json(int(n), [](double v) { return cora::lean::Tensor::encode(v); })));
    }
    Json request = Json::object();
    request.set("op", "nonlinearSys.outputSet")
        .set("dtype", cora::lean::dtype())
        .set("n", n)
        .set("m", g.input_dim())
        .set("p", int64_t(20))
        .set("g", trees)
        .set("R", lean::Zonotope(R).to_json())
        .set("U", lean::Zonotope(U).to_json());
    const Json reply = cora::lean::call(request);
    test::check(!reply.at("Y").is_null(), "outputSet: the oracle has a set");
    return lean::Reply(cora::lean::dtype(), reply).get<lean::Zonotope>("Y");
}

/// The values of an equation over random sets: n states, m inputs (none for m = 0).
void aux_case(oracle::Random &rnd, int64_t n, int64_t m, double size) {
    // 1. the equation and the sets
    const NonlinearSys g([](const Vars &x, const Vars &u) { return aux_outputs(x, u); }, n, m, 3);
    const Zonotope R = rnd.zonotope(n, n + 2) * size;
    const Tensor none = Tensor::zeros({0, m});
    const std::optional<Zonotope> U =
        m > 0 ? std::optional<Zonotope>(rnd.zonotope(m, 2) * size) : std::nullopt;
    // 2. CORA.cpp's values and the oracle's
    const Zonotope mine = priv_equation_set(g, R, U, 2);
    const Zonotope inputs = U ? *U : Zonotope(Tensor::zeros({0}), none);
    oracle::check("outputSet, n = " + std::to_string(n) + ", m = " + std::to_string(m), mine,
                  aux_theirs(g, R, inputs));
}

/// The outputs of the sets of a differential-algebraic system: y is a state of the equation.
void aux_das(oracle::Random &rnd) {
    // 1. x' = y, 0 = y - u, the outputs h(x, y, u) over [x; y] and u
    const DaeDynamics f = [](const Vars &, const Vars &y, const Vars &) { return Vars{y[0]}; };
    const DaeDynamics c = [](const Vars &, const Vars &y, const Vars &u) {
        return Vars{y[0] - u[0]};
    };
    const DaeDynamics h = [](const Vars &x, const Vars &y, const Vars &u) {
        return Vars{x[0] * y[0] + sin(u[0]), cos(x[0]) * u[0]};
    };
    const NonlinDASys sys(f, c, 1, 1, 1, h, 2);
    // 2. the sets of two steps and the inputs
    ReachSet<> S;
    S.time_step = 0.1;
    S.time_point = {rnd.zonotope(1, 2) * 0.3, rnd.zonotope(1, 3) * 0.3};
    S.time_interval = {rnd.zonotope(1, 3) * 0.3};
    S.algebraic = {rnd.zonotope(1, 2) * 0.3};
    const Zonotope U = rnd.zonotope(1, 2) * 0.1;
    ReachProblem<> problem;
    problem.input_set = U;
    problem.input = Tensor::zeros({1});
    const ReachSet<> Z = sys.output_set(S, problem);
    // 3. the oracle's, with [x; y] as the states of the equation
    const NonlinearSys g(
        [](const Vars &z, const Vars &u) {
            return Vars{z[0] * z[1] + sin(u[0]), cos(z[0]) * u[0]};
        },
        2, 1, 2);
    oracle::check("output_set over the step", Z.time_interval[0],
                  aux_theirs(g, S.time_interval[0].cart_prod(S.algebraic[0]), U));
    for (std::size_t k = 0; k < S.time_point.size(); ++k) {
        oracle::check("output_set at point " + std::to_string(k), Z.time_point[k],
                      aux_theirs(g, S.time_point[k].cart_prod(S.algebraic[0]), U));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (oracle::available()) {
        oracle::run("nonlinearSys.outputSet", [](oracle::Random &rnd) {
            for (const int64_t n : {1, 2, 4}) {
                for (const int64_t m : {0, 1, 2}) {
                    aux_case(rnd, n, m, 0.2);
                    aux_case(rnd, n, m, 1.5);
                }
            }
            aux_das(rnd);
        });
    }
    return test::finish("test_lean_nonlinear_sys_output_set");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
