// test_lean_nonlin_das_sys_newton - the solutions of Newton's method, proved by the oracle
//
// While results are checked, NonlinDASys::steady_state and consistent_initial_state return a point
// only if priv_newton_test proves a solution near it. It is the oracle's nonlinDASys.newtonTest,
// with the inverse of the Jacobian that CORA.cpp found: the same answers at the radius of the
// functions and at radii around the one where the answer changes. The constraint alone is sent as a
// system without states x whose inputs are x and u.

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@nonlinDASys/consistentInitialState.m
// ORACLE: contDynamics/@nonlinDASys/steadyState.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/linprog.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/nonlin_das_sys/private/priv.h"
#include "dynamics/nonlin_das_sys/private/priv_newton_proved.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using cora::tensor::Expr;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vars = std::vector<Expr>;
using Vec = std::vector<double>;

Json aux_column(const Vec &v) {
    return lean::Wire(lean::Tensor(Tensor::from_data(v, {int64_t(v.size()), 1}))).json;
}

/// The oracle's answer for f(., u) = 0 near c, R the inverse of the Jacobian.
bool aux_answer(const NonlinearSys &sys, const Vec &c, const Vec &u, double r, const Vec &R) {
    const int64_t n = sys.dim();
    Json f = Json::array(), rows = Json::array();
    for (const Expr &e : sys.expressions()) {
        f.push(Json::parse(e.to_json(int(n), [](double x) { return lean::Tensor::encode(x); })));
    }
    // the inverse row by row
    for (std::size_t i = 0; i < c.size(); ++i) {
        const auto from = R.begin() + std::ptrdiff_t(i * c.size());
        rows.push(lean::wire_scalars(Vec(from, from + std::ptrdiff_t(c.size()))));
    }
    // a system without states
    const Json request = Json::object()
                             .set("op", "nonlinDASys.newtonTest")
                             .set("dtype", lean::dtype())
                             .set("n", int64_t(0))
                             .set("p", n)
                             .set("m", int64_t(u.size()))
                             .set("f", Json::array())
                             .set("g", f)
                             .set("tuning", int64_t(53))
                             .set("u", aux_column(u))
                             .set("z", aux_column(c))
                             .set("r", lean::Tensor::encode(r))
                             .set("inverse", rows);
    return lean::Reply{lean::dtype(), lean::call(request)}.get<bool>("value");
}

/// Both answers agree at the radius of the functions, where a solution is proved, and at others.
void aux_compare(const std::string &what, const NonlinearSys &sys, const Vec &c, const Vec &u) {
    const Tensor like = Tensor::from_data(c, {int64_t(c.size())});
    const Vec R = priv_newton_inverse(sys, like, c, u);
    const double r = priv_newton_radius(c);
    test::check(priv_newton_test(sys, like, c, u, r, R), what + ": a solution is proved");
    // from radii below the residual to ones over which the Jacobian changes too much
    int proved = 0, radii = 0;
    for (const double radius : {r, 1e-18, 1e-16, 1e-14, 1e-12, 1e-4, 0.01, 0.1, 0.5, 1.0, 10.0}) {
        const bool mine = priv_newton_test(sys, like, c, u, radius, R);
        test::check(mine == aux_answer(sys, c, u, radius, R),
                    what + ": the same answer at the radius " + std::to_string(radius));
        proved += mine ? 1 : 0;
        ++radii;
    }
    test::check(proved > 0 && proved < radii, what + ": proved and not proved");
    // a point beside the solution
    Vec beside = c;
    beside.front() += 0.125;
    test::check(!priv_newton_test(sys, like, beside, u, r, R) && !aux_answer(sys, beside, u, r, R),
                what + ": a point beside it");
}

/// A system whose Jacobian has a zero first pivot: x1' = y1 - a, x2' = x1 - x2^3, 0 = y1 - x2 y2,
/// 0 = y2 + sin(y1) - u.
void aux_systems(oracle::Random &rnd) {
    const double a = rnd.uniform(0.8, 1.2);
    const NonlinDASys sys([a](const Vars &x, const Vars &y,
                              const Vars &) { return Vars{y[0] - a, x[0] - pow(x[1], 3)}; },
                          [](const Vars &x, const Vars &y, const Vars &u) {
                              return Vars{y[0] - x[1] * y[1], y[1] + sin(y[0]) - u[0]};
                          },
                          2, 1, 2);
    const Vec u{rnd.uniform(1.9, 2.1)};
    const Tensor x0 = test::vec({1.0, 1.0}), y0 = test::vec({1.0, 1.0}), u0 = test::vec(u);
    // the steady state: the states and the algebraic variables
    const auto [x, y] = sys.steady_state(x0, y0, u0);
    Vec z = x.data();
    const Vec algebraic = y.data();
    z.insert(z.end(), algebraic.begin(), algebraic.end());
    aux_compare("steady state", priv_dae_stacked(sys), z, u);
    // the algebraic variables of a state, under the inputs (x, u)
    const Tensor state = test::vec({rnd.uniform(0.9, 1.1), rnd.uniform(0.9, 1.1)});
    Vec inputs = state.data();
    inputs.push_back(u.front());
    aux_compare("consistent state", priv_algebraic_system(sys),
                sys.consistent_initial_state(state, y0, u0).data(), inputs);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("nonlinDASys.newtonTest")) {
        return test::finish("lean nonlinDASys newton");
    }
    // the proofs on the backend pass too, where they are off by default
    const LinProgCheckScope checked("on");
    oracle::run("nonlinDASys.newtonTest", aux_systems);
    return test::finish("lean nonlinDASys newton");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
