// expr_program - a program of CORA.cpp's expressions, step by step, for the oracle's global.expr
//
// Syntax:
//           test::expr::Program p;
//           const int x = p.var(0), f = p.times(x, p.c(2.0));
//           request.set("program", p.steps);
//           const Expr &e = p.at(f);
//           std::string s = test::expr::tree(e);
//
// Description:
//           Each step is built by CORA.cpp (none where it raises) and recorded as the oracle's
//           step: const, var, plus, minus, times, rdivide, neg, pow, rpow, fn, diff. tree prints an
//           expression as the oracle does: (c v), (x i), (add a b), (pow a n), (rpow a p), (sin a).
//
// See also: test_lean_expr.cpp, test_lean_system_derivatives.cpp

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/oracle/tensor.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace test::expr {

using cora::Json;
using cora::tensor::Expr;
using cora::tensor::ExprOp;
using cora::tensor::ExprView;

/// The names of the functions of one operand, as the oracle's ExprFn.
inline const std::vector<std::pair<ExprOp, std::string>> &functions() {
    static const std::vector<std::pair<ExprOp, std::string>> table = {
        {ExprOp::sin, "sin"},     {ExprOp::cos, "cos"},    {ExprOp::tan, "tan"},
        {ExprOp::exp, "exp"},     {ExprOp::log, "log"},    {ExprOp::asin, "asin"},
        {ExprOp::acos, "acos"},   {ExprOp::atan, "atan"},  {ExprOp::sinh, "sinh"},
        {ExprOp::cosh, "cosh"},   {ExprOp::tanh, "tanh"},  {ExprOp::asinh, "asinh"},
        {ExprOp::acosh, "acosh"}, {ExprOp::atanh, "atanh"}};
    return table;
}

/// The name of a node's operation (sum and the like as the oracle prints them).
inline std::string op_name(ExprOp op) {
    for (const auto &[o, name] : functions()) {
        if (o == op) {
            return name;
        }
    }
    switch (op) {
    case ExprOp::add:
        return "add";
    case ExprOp::sub:
        return "sub";
    case ExprOp::mul:
        return "mul";
    case ExprOp::div:
        return "div";
    default:
        return "neg";
    }
}

/// A double as the oracle prints it in a tree.
inline std::string number(double v) { return "\"" + cora::lean::Tensor::encode(v) + "\""; }

/// The tree as the oracle prints it: (c v), (x i), (add a b), (pow a n), (rpow a p), (sin a).
inline std::string tree(const Expr &e) {
    const ExprView v = e.view();
    switch (v.op) {
    case ExprOp::constant:
        return "(c " + number(v.value) + ")";
    case ExprOp::var:
        return "(x " + std::to_string(v.index) + ")";
    case ExprOp::add:
    case ExprOp::sub:
    case ExprOp::mul:
    case ExprOp::div:
        return "(" + op_name(v.op) + " " + tree(v.a) + " " + tree(v.b) + ")";
    case ExprOp::pow:
        return "(pow " + tree(v.a) + " " + std::to_string(v.index) + ")";
    case ExprOp::rpow:
        return "(rpow " + tree(v.a) + " " + number(v.value) + ")";
    default:
        return "(" + op_name(v.op) + " " + tree(v.a) + ")";
    }
}

/// A program: CORA.cpp's expression of each step (none where it raised) and the step for the
/// oracle.
struct Program {
    using E = const Expr &;
    std::vector<std::optional<Expr>> built;
    Json steps = Json::array();

    /// The step's expression; an operand that raised raises again.
    const Expr &at(int k) const {
        if (!built[std::size_t(k)]) {
            throw std::runtime_error("the operand raised");
        }
        return *built[std::size_t(k)];
    }

    /// Records the step and CORA.cpp's result of `make`.
    template <class F>
    int add(Json step, F make) {
        steps.push(std::move(step));
        try {
            built.emplace_back(make());
        } catch (const std::exception &) {
            built.emplace_back(std::nullopt);
        }
        return int(built.size()) - 1;
    }

    // the leaves
    int var(int i) {
        return add(Json::object().set("op", "var").set("i", i), [&] { return Expr::var(i); });
    }
    int c(double v) {
        return add(Json::object().set("op", "const").set("v", cora::lean::wire_scalar(v)),
                   [&] { return Expr(v); });
    }
    /// A step of two operands.
    template <class F>
    int two(const char *op, int a, int b, F f) {
        return add(Json::object().set("op", op).set("a", a).set("b", b),
                   [&] { return f(at(a), at(b)); });
    }
    int plus(int a, int b) {
        return two("plus", a, b, [](E x, E y) { return x + y; });
    }
    int minus(int a, int b) {
        return two("minus", a, b, [](E x, E y) { return x - y; });
    }
    int times(int a, int b) {
        return two("times", a, b, [](E x, E y) { return x * y; });
    }
    int rdivide(int a, int b) {
        return two("rdivide", a, b, [](E x, E y) { return x / y; });
    }
    // the operations of one operand
    int neg(int a) {
        return add(Json::object().set("op", "neg").set("a", a), [&] { return -at(a); });
    }
    int pow(int a, int n) {
        return add(Json::object().set("op", "pow").set("a", a).set("n", n),
                   [&] { return cora::tensor::pow(at(a), n); });
    }
    int rpow(int a, double p) {
        return add(
            Json::object().set("op", "rpow").set("a", a).set("p", cora::lean::wire_scalar(p)),
            [&] { return cora::tensor::pow(at(a), p); });
    }
    int fn(ExprOp op, int a) {
        return add(Json::object().set("op", "fn").set("f", op_name(op)).set("a", a),
                   [&] { return Expr::function(op, at(a)); });
    }
    int diff(int a, int i) {
        return add(Json::object().set("op", "diff").set("a", a).set("i", i),
                   [&] { return at(a).diff(i); });
    }
};

/// A program to compare on: its variables n, the Jacobian `jac` (rows x n, as steps) and the
/// domain [lo, hi] of the variables, in which boxes are at most `width` wide; with `square`, the
/// step that is the square of the first variable.
struct Sample {
    std::string name;
    Program p;
    int n = 0;
    std::vector<int> jac;
    int rows = 0;
    double lo = 0, hi = 0, width = 0;
    int square = -1;
};

/// The Jacobian and the Hessians of the fields f by the n variables, as steps, row-major.
inline std::vector<int> derivatives(Program &p, const std::vector<int> &f, int n) {
    std::vector<int> jac;
    for (const int fi : f) {
        for (int j = 0; j < n; ++j) {
            jac.push_back(p.diff(fi, j));
        }
    }
    for (const int d : std::vector<int>(jac)) {
        for (int k = 0; k < n; ++k) {
            p.diff(d, k);
        }
    }
    return jac;
}

/// The programs: the fields and Jacobians of van der Pol, a pendulum, a tank and every elementary
/// function, the folding cases and the raising ranges.
inline std::vector<Sample> samples() {
    std::vector<Sample> all;
    // van der Pol: x1' = x2, x2' = mu (1 - x1^2) x2 - x1
    {
        Program p;
        const int x1 = p.var(0), x2 = p.var(1), mu = p.c(1.5), one = p.c(1.0);
        const int sq = p.pow(x1, 2);
        const int f2 = p.minus(p.times(p.times(mu, p.minus(one, sq)), x2), x1);
        const std::vector<int> jac = derivatives(p, {x2, f2}, 2);
        all.push_back({"van der Pol", p, 2, jac, 2, -2.0, 2.0, 0.5, sq});
    }
    // a pendulum with friction and an input: sin, cos, a quotient by a constant
    {
        Program p;
        const int th = p.var(0), w = p.var(1), u = p.var(2);
        const int g = p.c(9.81), l = p.c(0.7), d = p.c(0.25);
        const int f2 =
            p.plus(p.minus(p.neg(p.rdivide(p.times(g, p.fn(ExprOp::sin, th)), l)), p.times(d, w)),
                   p.times(p.fn(ExprOp::cos, th), u));
        const std::vector<int> jac = derivatives(p, {w, f2}, 3);
        all.push_back({"pendulum", p, 3, jac, 2, -3.0, 3.0, 1.0, -1});
    }
    // a tank: a square root, a quotient by a state, exp and log
    {
        Program p;
        const int h = p.var(0), q = p.var(1), k = p.c(0.3), two = p.c(2.0);
        const int out = p.times(k, p.fn(ExprOp::exp, p.rdivide(q, p.plus(h, two))));
        const int f1 = p.minus(p.fn(ExprOp::log, p.plus(q, two)), out);
        const int f2 = p.times(p.rpow(h, 0.5), q);
        const std::vector<int> jac = derivatives(p, {f1, f2}, 2);
        all.push_back({"tank", p, 2, jac, 2, 0.2, 3.0, 0.6, -1});
    }
    // every elementary function of a variable, with its first and second derivatives
    {
        Program p;
        const int x = p.var(0);
        std::vector<int> f;
        for (const auto &[op, name] : test::expr::functions()) {
            // the argument in the function's domain: [0.1, 0.9], acosh's above 1
            const int arg = p.plus(p.times(p.c(0.4), x), p.c(op == ExprOp::acosh ? 1.5 : 0.5));
            f.push_back(p.fn(op, arg));
        }
        const std::vector<int> jac = derivatives(p, f, 1);
        all.push_back({"elementary functions", p, 1, jac, int(f.size()), -1.0, 1.0, 0.4, -1});
    }
    // the folding: constants, 0 and 1, integral exponents, and the errors
    {
        Program p;
        const int x = p.var(0), y = p.var(1), zero = p.c(0.0), one = p.c(1.0);
        const int a = p.c(0.1), b = p.c(0.2), mz = p.c(-0.0);
        p.plus(a, b), p.minus(a, b), p.times(a, b), p.neg(a), p.neg(x), p.plus(zero, x);
        p.plus(x, zero), p.minus(x, zero), p.minus(zero, x), p.times(zero, x);
        p.times(x, mz), p.times(one, y), p.times(y, one), p.rdivide(zero, x);
        p.rdivide(x, one), p.rdivide(x, zero), p.rdivide(a, b), p.pow(x, 0), p.pow(x, 1);
        p.pow(x, -3), p.rpow(x, 2.0), p.rpow(x, -1.0), p.rpow(x, 1.5), p.rpow(y, 0.5);
        p.pow(p.plus(x, y), 4), p.rdivide(one, p.pow(y, 2)), p.fn(ExprOp::tan, x);
        p.diff(p.fn(ExprOp::log, zero), 0), p.diff(p.rdivide(x, y), 1);
        p.diff(p.rdivide(p.c(3.0), p.times(x, y)), 0), p.var(5);
        all.push_back({"folding", p, 2, std::vector<int>{}, 0, 0.3, 1.2, 0.5, -1});
    }
    // ranges that raise: a divisor and a tan over a pole, a root of a negative range
    {
        Program p;
        const int x = p.var(0);
        p.rdivide(p.c(1.0), x), p.fn(ExprOp::tan, p.times(x, p.c(2.0))), p.rpow(x, 0.5);
        p.pow(x, -2), p.fn(ExprOp::sin, x), p.fn(ExprOp::cos, p.times(x, p.c(3.0)));
        all.push_back({"raising ranges", p, 1, std::vector<int>{}, 0, -2.0, 2.0, 1.5, -1});
    }
    return all;
}

/// CORA.cpp's values are the oracle's bit for bit, except that a NaN agrees with a NaN and -0 with
/// 0: the wire's scalars are rationals, with no sign of a NaN or a zero.
inline void same_values(const std::string &what, const std::vector<double> &mine,
                        const std::vector<double> &lean) {
    bool same = mine.size() == lean.size();
    for (std::size_t i = 0; same && i < mine.size(); ++i) {
        same = (std::isnan(mine[i]) && std::isnan(lean[i])) || (mine[i] == 0 && lean[i] == 0) ||
               test::oracle::agree_value(mine[i], lean[i]);
    }
    test::check(same, what + ": exactly the oracle's values");
}

/// Whether the oracle refused the value (std::pow or atanh).
inline bool refused(const Json &r) {
    return !r.at("raised").is_null() && r.at("raised").text.rfind("unsupported", 0) == 0;
}

/// The program's request at the dtype of the pass, without what to evaluate.
inline Json request(const Sample &s) {
    return Json::object()
        .set("op", "global.expr")
        .set("dtype", cora::lean::dtype())
        .set("program", s.p.steps);
}

} // namespace test::expr

// ---------------------------------------  END OF CODE  ---------------------------------------- //
