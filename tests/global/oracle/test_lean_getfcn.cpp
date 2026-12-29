// test_lean_getfcn - the right-hand sides of the nonlinear systems against the CORALean oracle
//
// Bit for bit at points: dynamics of a NonlinearSys, of a NonlinParamSys at parameters (at) and
// the dynamics and constraints of a NonlinDASys against CORALean's evaluation of the same
// expressions (global.expr, ExprData.evalFloat).

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@nonlinearSys/getfcn.m
// ORACLE: contDynamics/@nonlinParamSys/getfcn.m
// ORACLE: contDynamics/@nonlinDASys/getfcn.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/tensor/tensor.h"
#include "expr_program.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using cora::Json;
using cora::Tensor;
using namespace cora::tensor;
using namespace cora::dynamics;
namespace oracle = test::oracle;
using test::expr::Program;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vars = std::vector<Expr>;

/// The steps of the program that build the expression e; the last one is e.
int aux_emit(Program &p, const Expr &e) {
    const ExprView v = e.view();
    // the operands first, so that a step refers to earlier ones only
    switch (v.op) {
    case ExprOp::constant:
        return p.c(v.value);
    case ExprOp::var:
        return p.var(v.index);
    case ExprOp::add: {
        const int a = aux_emit(p, v.a), b = aux_emit(p, v.b);
        return p.plus(a, b);
    }
    case ExprOp::sub: {
        const int a = aux_emit(p, v.a), b = aux_emit(p, v.b);
        return p.minus(a, b);
    }
    case ExprOp::mul: {
        const int a = aux_emit(p, v.a), b = aux_emit(p, v.b);
        return p.times(a, b);
    }
    case ExprOp::div: {
        const int a = aux_emit(p, v.a), b = aux_emit(p, v.b);
        return p.rdivide(a, b);
    }
    // the operations of one operand
    case ExprOp::neg:
        return p.neg(aux_emit(p, v.a));
    case ExprOp::pow:
        return p.pow(aux_emit(p, v.a), v.index);
    case ExprOp::rpow:
        return p.rpow(aux_emit(p, v.a), v.value);
    default:
        return p.fn(v.op, aux_emit(p, v.a));
    }
}

/// The variables first, first + 1, ..., k of them.
Vars aux_vars(int first, int k) {
    Vars x;
    for (int i = 0; i < k; ++i) {
        x.push_back(Expr::var(first + i));
    }
    return x;
}

/// The values (b, rows) that CORA.cpp computes equal those of the oracle for the expressions f at
/// the points, one row of all variables each.
void aux_check(const std::string &what, const Vars &f,
               const std::vector<std::vector<double>> &points, const Tensor &mine) {
    // one program for all components, which shares nothing between them
    Program p;
    std::vector<int> steps;
    for (const Expr &e : f) {
        steps.push_back(aux_emit(p, e));
    }
    Json pts = Json::array();
    for (const std::vector<double> &pt : points) {
        pts.push(cora::lean::wire_scalars(pt));
    }
    const Json reply = cora::lean::call(Json::object()
                                            .set("op", "global.expr")
                                            .set("dtype", "nearest")
                                            .set("program", p.steps)
                                            .set("points", pts));
    // one component at a time, over all points
    const std::vector<double> got = mine.data();
    for (std::size_t i = 0; i < f.size(); ++i) {
        const std::vector<double> lean =
            cora::lean::read_scalars(reply.at("values")[std::size_t(steps[i])].at("v"));
        std::vector<double> column;
        column.reserve(points.size());
        for (std::size_t q = 0; q < points.size(); ++q) {
            column.push_back(got[q * f.size() + i]);
        }
        test::expr::same_values(what + " component " + std::to_string(i), column, lean);
    }
}

/// b random points of n variables, in [lo, hi].
std::vector<std::vector<double>> aux_points(oracle::Random &rnd, int b, int n, double lo,
                                            double hi) {
    std::vector<std::vector<double>> out(static_cast<std::size_t>(b),
                                         std::vector<double>(static_cast<std::size_t>(n)));
    for (auto &pt : out) {
        for (double &v : pt) {
            v = rnd.uniform(lo, hi);
        }
    }
    return out;
}

/// The variables first .. first + k - 1 of the points as a tensor (b, k).
Tensor aux_slice(const std::vector<std::vector<double>> &points, int first, int k) {
    std::vector<double> data;
    for (const auto &pt : points) {
        data.insert(data.end(), pt.begin() + first, pt.begin() + first + k);
    }
    return Tensor::from_data(data, {int64_t(points.size()), int64_t(k)});
}

/// Van der Pol with an input, a tank with every kind of operation.
Vars aux_field(const Vars &x, const Vars &u) {
    return {x[1], (1.5 - pow(x[0], 2) * 1.5) * x[1] - x[0] + u[0]};
}

Vars aux_functions(const Vars &x, const Vars &u) {
    return {sin(x[0]) * cos(x[1]) - exp(-x[2] / 3.0) + u[0],
            log(x[1] + 2.0) / (x[0] + 3.0) + atan(x[2]) * tanh(x[0]),
            sqrt(x[2] + 4.0) * 0.3 - x[0] * x[1] * x[2]};
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }

    oracle::run("global.expr", [](oracle::Random &rnd) {
        if (oracle::pass() != "lean") {
            return; // the values are compared on lean
        }
        const auto vdp = aux_points(rnd, 5, 3, -2.0, 2.0);
        const NonlinearSys sys([](const Vars &x, const Vars &u) { return aux_field(x, u); }, 2, 1);
        aux_check("nonlinearSys van der Pol", aux_field(aux_vars(0, 2), aux_vars(2, 1)), vdp,
                  sys.dynamics(aux_slice(vdp, 0, 2), aux_slice(vdp, 2, 1)));
        const auto points = aux_points(rnd, 5, 4, -1.0, 1.0);
        const NonlinearSys functions(
            [](const Vars &x, const Vars &u) { return aux_functions(x, u); }, 3, 1);
        aux_check("nonlinearSys functions", aux_functions(aux_vars(0, 3), aux_vars(3, 1)), points,
                  functions.dynamics(aux_slice(points, 0, 3), aux_slice(points, 3, 1)));

        // parameters as constants of the expressions
        const auto param = [](const Vars &x, const Vars &u, const Vars &q) {
            return Vars{q[0] * x[1] + u[0], -q[1] * sin(x[0]) - x[1] * q[0] * q[1]};
        };
        const NonlinParamSys P(param, 2, 1, 2);
        const double a = rnd.uniform(0.1, 2.0), b = rnd.uniform(0.1, 2.0);
        aux_check("nonlinParamSys at", param(aux_vars(0, 2), aux_vars(2, 1), {Expr(a), Expr(b)}),
                  vdp, P.at(Tensor({a, b})).dynamics(aux_slice(vdp, 0, 2), aux_slice(vdp, 2, 1)));

        // a differential-algebraic system: f and g of (x, y, u)
        const auto f = [](const Vars &x, const Vars &y, const Vars &u) {
            return Vars{y[0] - x[0] * x[0], x[0] * y[0] - x[1] + u[0]};
        };
        const auto g = [](const Vars &x, const Vars &y, const Vars &) {
            return Vars{y[0] - exp(x[1]) * 0.5 + x[0] / 3.0};
        };
        const NonlinDASys D(f, g, 2, 1, 1);
        const auto dae = aux_points(rnd, 5, 4, -1.0, 1.0);
        const Tensor x = aux_slice(dae, 0, 2), y = aux_slice(dae, 2, 1), u = aux_slice(dae, 3, 1);
        aux_check("nonlinDASys dynamics", f(aux_vars(0, 2), aux_vars(2, 1), aux_vars(3, 1)), dae,
                  D.dynamics(x, y, u));
        aux_check("nonlinDASys constraints", g(aux_vars(0, 2), aux_vars(2, 1), aux_vars(3, 1)), dae,
                  D.constraints(x, y, u));
    });
    return test::finish("lean getfcn");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
