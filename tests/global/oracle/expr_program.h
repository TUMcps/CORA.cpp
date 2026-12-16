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

} // namespace test::expr

// ---------------------------------------  END OF CODE  ---------------------------------------- //
