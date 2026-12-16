// test_lean_expr - symbolic expressions against CORALean's ExprData (global.expr)
//
// The oracle builds the same programs by CORA.cpp's constructors (ExprData.plusFloat, timesFloat,
// rdivideFloat, minusFloat, negFloat, powIntFloat, powRealFloat, diffFloat): every tree, folded
// constants included, and every error is the oracle's. The values at points (eval, eval_tensor of
// one and of many, eval_matrix) and the ranges over boxes (enclose of one and of many,
// enclose_nonzero) agree bit for bit on the lean pass, a zero up to its sign and a NaN up to its
// payload (the wire carries neither); square of a range against the oracle's range of x^2, the
// same value. The programs: the fields, Jacobians and Hessians of van der Pol, a pendulum, a tank
// and every elementary function, the folding cases and the raising ranges. The oracle refuses
// std::pow (a real power other than 1/2) and atanh; those values alone are not compared. to_json
// and to_string print an expression and are not compared.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/expr/build
// ORACLE: coracpp/expr/diff
// ORACLE: coracpp/expr/eval

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using cora::Json;
using cora::Tensor;
using namespace cora::tensor;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The names of the functions of one operand, as the oracle's ExprFn.
const std::vector<std::pair<ExprOp, std::string>> &aux_functions() {
    static const std::vector<std::pair<ExprOp, std::string>> table = {
        {ExprOp::sin, "sin"},     {ExprOp::cos, "cos"},    {ExprOp::tan, "tan"},
        {ExprOp::exp, "exp"},     {ExprOp::log, "log"},    {ExprOp::asin, "asin"},
        {ExprOp::acos, "acos"},   {ExprOp::atan, "atan"},  {ExprOp::sinh, "sinh"},
        {ExprOp::cosh, "cosh"},   {ExprOp::tanh, "tanh"},  {ExprOp::asinh, "asinh"},
        {ExprOp::acosh, "acosh"}, {ExprOp::atanh, "atanh"}};
    return table;
}

/// The name of a node's operation (sum and the like as the oracle prints them).
std::string aux_name(ExprOp op) {
    for (const auto &[o, name] : aux_functions()) {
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
std::string aux_number(double v) { return "\"" + cora::lean::Tensor::encode(v) + "\""; }

/// The tree as the oracle prints it: (c v), (x i), (add a b), (pow a n), (rpow a p), (sin a).
std::string aux_tree(const Expr &e) {
    const ExprView v = e.view();
    switch (v.op) {
    case ExprOp::constant:
        return "(c " + aux_number(v.value) + ")";
    case ExprOp::var:
        return "(x " + std::to_string(v.index) + ")";
    case ExprOp::add:
    case ExprOp::sub:
    case ExprOp::mul:
    case ExprOp::div:
        return "(" + aux_name(v.op) + " " + aux_tree(v.a) + " " + aux_tree(v.b) + ")";
    case ExprOp::pow:
        return "(pow " + aux_tree(v.a) + " " + std::to_string(v.index) + ")";
    case ExprOp::rpow:
        return "(rpow " + aux_tree(v.a) + " " + aux_number(v.value) + ")";
    default:
        return "(" + aux_name(v.op) + " " + aux_tree(v.a) + ")";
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
        return add(Json::object().set("op", "fn").set("f", aux_name(op)).set("a", a),
                   [&] { return Expr::function(op, at(a)); });
    }
    int diff(int a, int i) {
        return add(Json::object().set("op", "diff").set("a", a).set("i", i),
                   [&] { return at(a).diff(i); });
    }
};

/// The Jacobian and the Hessians of the fields f by the n variables, as steps, row-major.
std::vector<int> aux_derivatives(Program &p, const std::vector<int> &f, int n) {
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

/// The variables of the points as columns (b, 1) of the lean pass's backend.
std::vector<Tensor> aux_columns(const std::vector<std::vector<double>> &points, int n) {
    std::vector<double> X;
    for (int i = 0; i < n; ++i) {
        for (const auto &pt : points) {
            X.push_back(pt[std::size_t(i)]);
        }
    }
    return variable_columns(Tensor::from_data(X, {n, int64_t(points.size())}));
}

/// CORA.cpp's values are the oracle's bit for bit, except that a NaN agrees with a NaN and -0 with
/// 0: the wire's scalars are rationals, with no sign of a NaN or a zero.
void aux_same(const std::string &what, const std::vector<double> &mine,
              const std::vector<double> &lean) {
    bool same = mine.size() == lean.size();
    for (std::size_t i = 0; same && i < mine.size(); ++i) {
        same = (std::isnan(mine[i]) && std::isnan(lean[i])) || (mine[i] == 0 && lean[i] == 0) ||
               oracle::agree_value(mine[i], lean[i]);
    }
    test::check(same, what + ": exactly the oracle's values");
}

/// Whether the oracle refused the value (std::pow or atanh).
bool aux_refused(const Json &r) {
    return !r.at("raised").is_null() && r.at("raised").text.rfind("unsupported", 0) == 0;
}

/// Each tree and error is the oracle's.
void aux_check_trees(const Program &p, const Json &reply) {
    for (std::size_t k = 0; k < p.built.size(); ++k) {
        const Json &tree = reply.at("trees")[k];
        const bool raised = !reply.at("raised")[k].is_null();
        test::check(raised == !p.built[k], "step " + std::to_string(k) + ": raises as the oracle");
        if (p.built[k] && !raised) {
            test::check(aux_tree(*p.built[k]) == tree.text,
                        "step " + std::to_string(k) + ": the oracle's tree " + tree.text);
        }
    }
}

/// The values at the points: each expression, the program at once, and eval at the first point.
int aux_check_values(const Program &p, const Json &reply,
                     const std::vector<std::vector<double>> &points, int n) {
    const std::vector<Tensor> x = aux_columns(points, n);
    std::vector<Expr> all;
    std::vector<std::vector<double>> theirs;
    int compared = 0;
    for (std::size_t k = 0; k < p.built.size(); ++k) {
        const Json &r = reply.at("values")[k];
        if (!p.built[k] || aux_refused(r)) {
            continue;
        }
        // an error of the oracle is one of CORA.cpp
        if (!r.at("raised").is_null()) {
            bool raised = false;
            try {
                p.built[k]->eval_tensor(x);
            } catch (const std::exception &) {
                raised = true;
            }
            test::check(raised, "step " + std::to_string(k) + ": raises as the oracle");
            continue;
        }
        const std::vector<double> lean = cora::lean::read_scalars(r.at("v"));
        const std::string what = "step " + std::to_string(k);
        aux_same(what + ": eval_tensor", p.built[k]->eval_tensor(x).data(), lean);
        aux_same(what + ": eval", {p.built[k]->eval(points[0])}, {lean[0]});
        all.push_back(*p.built[k]);
        theirs.push_back(lean);
        ++compared;
    }
    // the program at once: the evaluator shares what the expressions have in common
    const std::vector<Tensor> values = Expr::eval_tensor(all, x);
    for (std::size_t k = 0; k < values.size(); ++k) {
        aux_same("eval_tensor of many, " + std::to_string(k), values[k].data(), theirs[k]);
    }
    return compared;
}

/// The ranges over the boxes: each expression, and the program at once.
int aux_check_ranges(const Program &p, const Json &reply, const std::vector<Range> &X) {
    std::vector<Expr> all;
    std::vector<std::pair<std::vector<double>, std::vector<double>>> theirs;
    int compared = 0;
    // each step the oracle did not refuse
    for (std::size_t k = 0; k < p.built.size(); ++k) {
        const Json &r = reply.at("ranges")[k];
        if (!p.built[k] || aux_refused(r)) {
            continue;
        }
        const std::string what = "step " + std::to_string(k);
        std::optional<Range> mine;
        try {
            mine = p.built[k]->enclose(X);
        } catch (const std::exception &) {
            mine = std::nullopt; // CORA.cpp raised: the oracle must have raised too
        }
        test::check(mine.has_value() == r.at("raised").is_null(),
                    what + ": encloses as the oracle");
        if (!mine || !r.at("raised").is_null()) {
            continue;
        }
        const std::vector<double> lo = cora::lean::read_scalars(r.at("box").at("lo")),
                                  hi = cora::lean::read_scalars(r.at("box").at("hi"));
        aux_same(what + ": enclose lo", mine->lo.data(), lo);
        aux_same(what + ": enclose hi", mine->hi.data(), hi);
        all.push_back(*p.built[k]);
        theirs.emplace_back(lo, hi);
        ++compared;
    }
    // the program at once
    const std::vector<Range> ranges = Expr::enclose(all, X);
    for (std::size_t k = 0; k < ranges.size(); ++k) {
        aux_same("enclose of many, " + std::to_string(k), ranges[k].lo.data(), theirs[k].first);
        aux_same("enclose of many, " + std::to_string(k), ranges[k].hi.data(), theirs[k].second);
    }
    return compared;
}

/// The Jacobian at each point by eval_matrix, and the ranges of its nonzero entries.
void aux_check_matrix(const Program &p, const Json &reply, const std::vector<int> &jac, int rows,
                      int n, const std::vector<std::vector<double>> &points,
                      const std::vector<Range> &X) {
    // the entries of the Jacobian
    std::vector<Expr> exprs;
    exprs.reserve(jac.size());
    for (const int k : jac) {
        exprs.push_back(*p.built[std::size_t(k)]);
    }
    const Json &m = reply.at("matrices");
    test::check(m.at("raised").is_null() || aux_refused(m), "the Jacobian evaluates in the oracle");
    for (std::size_t q = 0; q < points.size() && m.at("raised").is_null(); ++q) {
        const std::vector<Tensor> x = aux_columns({points[q]}, n);
        const Tensor M = Expr::eval_matrix(exprs, 0, rows, n, x, x[0]);
        test::check(M.ndim() == 2 && M.shape()[0] == rows && M.shape()[1] == n,
                    "eval_matrix: rows x n");
        aux_same("eval_matrix at point " + std::to_string(q), M.data(),
                 cora::lean::read_scalars(m.at("m")[q]));
    }
    // the nonzero entries' ranges
    const Json &z = reply.at("nonzero");
    test::check(z.at("raised").is_null() || aux_refused(z), "the ranges of the Jacobian");
    if (!z.at("raised").is_null()) {
        return;
    }
    const std::vector<std::optional<Range>> mine = Expr::enclose_nonzero(exprs, X);
    for (std::size_t k = 0; k < mine.size(); ++k) {
        const Json &r = z.at("ranges")[k];
        test::check(mine[k].has_value() == !r.is_null(), "enclose_nonzero: the same zeros");
        if (mine[k] && !r.is_null()) {
            const std::vector<double> lo = cora::lean::read_scalars(r.at("lo")),
                                      hi = cora::lean::read_scalars(r.at("hi"));
            aux_same("enclose_nonzero lo", mine[k]->lo.data(), lo);
            aux_same("enclose_nonzero hi", mine[k]->hi.data(), hi);
        }
    }
}

/// One program against the oracle: trees, values at the points, ranges over the boxes, and the
/// Jacobian `jac` (rows x n) by eval_matrix and enclose_nonzero; with `square`, the square of the
/// first variable's range against the oracle's range of that step (x^2, the same value).
void aux_compare(const std::string &name, const Program &p, int n, const std::vector<int> &jac,
                 int rows, oracle::Random &rnd, double lo, double hi, double width,
                 int square = -1) {
    // 1. points and boxes in the domain
    std::vector<std::vector<double>> points(3, std::vector<double>(std::size_t(n)));
    std::vector<std::vector<double>> blo(2, std::vector<double>(std::size_t(n))), bhi = blo;
    for (auto &pt : points) {
        for (double &v : pt) {
            v = rnd.uniform(lo, hi);
        }
    }
    // the boxes start in the domain and are at most `width` wide
    for (std::size_t b = 0; b < blo.size(); ++b) {
        for (std::size_t i = 0; i < std::size_t(n); ++i) {
            blo[b][i] = rnd.uniform(lo, hi - width);
            bhi[b][i] = blo[b][i] + rnd.uniform(0.0, width);
        }
    }
    // 2. the request
    Json pts = Json::array(), boxes = Json::array(), ids = Json::array();
    for (const auto &pt : points) {
        pts.push(cora::lean::wire_scalars(pt));
    }
    for (std::size_t b = 0; b < blo.size(); ++b) {
        boxes.push(Json::object()
                       .set("lo", cora::lean::wire_scalars(blo[b]))
                       .set("hi", cora::lean::wire_scalars(bhi[b])));
    }
    for (const int k : jac) {
        ids.push(k);
    }
    // the program with its points, boxes and Jacobian
    Json request = Json::object();
    request.set("op", "global.expr")
        .set("dtype", cora::lean::dtype())
        .set("program", p.steps)
        .set("points", pts)
        .set("boxes", boxes);
    if (!jac.empty()) {
        request
            .set("matrix",
                 Json::object().set("exprs", ids).set("first", 0).set("rows", rows).set("cols", n))
            .set("nonzero", ids);
    }
    const Json reply = cora::lean::call(request);
    // 3. the trees, the values and the ranges; the boxes of the variables as (b, 1) ranges
    aux_check_trees(p, reply);
    std::vector<Range> X;
    for (int i = 0; i < n; ++i) {
        std::vector<double> l, h;
        for (std::size_t b = 0; b < blo.size(); ++b) {
            l.push_back(blo[b][std::size_t(i)]);
            h.push_back(bhi[b][std::size_t(i)]);
        }
        X.emplace_back(Tensor::from_data(l, {int64_t(l.size()), 1}),
                       Tensor::from_data(h, {int64_t(h.size()), 1}));
    }
    const int values = aux_check_values(p, reply, points, n);
    const int ranges = aux_check_ranges(p, reply, X);
    test::check(values > 0 && ranges > 0, name + ": values and ranges compared");
    if (!jac.empty()) {
        aux_check_matrix(p, reply, jac, rows, n, points, X);
    }
    // 4. the square of a range
    if (square >= 0) {
        const Json &r = reply.at("ranges")[std::size_t(square)].at("box");
        const Range S = cora::tensor::square(X[0]);
        aux_same("square lo", S.lo.data(), cora::lean::read_scalars(r.at("lo")));
        aux_same("square hi", S.hi.data(), cora::lean::read_scalars(r.at("hi")));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("global.expr", [](oracle::Random &rnd) {
        if (oracle::pass() != "lean") {
            return; // the trees are the backend's own; the values are compared on lean
        }
        // 1. van der Pol: x1' = x2, x2' = mu (1 - x1^2) x2 - x1
        {
            Program p;
            const int x1 = p.var(0), x2 = p.var(1), mu = p.c(1.5), one = p.c(1.0);
            const int sq = p.pow(x1, 2);
            const int f2 = p.minus(p.times(p.times(mu, p.minus(one, sq)), x2), x1);
            const std::vector<int> jac = aux_derivatives(p, {x2, f2}, 2);
            aux_compare("van der Pol", p, 2, jac, 2, rnd, -2.0, 2.0, 0.5, sq);
        }
        // 2. a pendulum with friction and an input: sin, cos, a quotient by a constant
        {
            Program p;
            const int th = p.var(0), w = p.var(1), u = p.var(2);
            const int g = p.c(9.81), l = p.c(0.7), d = p.c(0.25);
            const int f2 = p.plus(
                p.minus(p.neg(p.rdivide(p.times(g, p.fn(ExprOp::sin, th)), l)), p.times(d, w)),
                p.times(p.fn(ExprOp::cos, th), u));
            const std::vector<int> jac = aux_derivatives(p, {w, f2}, 3);
            aux_compare("pendulum", p, 3, jac, 2, rnd, -3.0, 3.0, 1.0);
        }
        // 3. a tank: a square root, a quotient by a state, exp and log
        {
            Program p;
            const int h = p.var(0), q = p.var(1), k = p.c(0.3), two = p.c(2.0);
            const int out = p.times(k, p.fn(ExprOp::exp, p.rdivide(q, p.plus(h, two))));
            const int f1 = p.minus(p.fn(ExprOp::log, p.plus(q, two)), out);
            const int f2 = p.times(p.rpow(h, 0.5), q);
            const std::vector<int> jac = aux_derivatives(p, {f1, f2}, 2);
            aux_compare("tank", p, 2, jac, 2, rnd, 0.2, 3.0, 0.6);
        }
        // 4. every elementary function of a variable, with its first and second derivatives
        {
            Program p;
            const int x = p.var(0);
            std::vector<int> f;
            for (const auto &[op, name] : aux_functions()) {
                // the argument in the function's domain: [0.1, 0.9], acosh's above 1
                const int arg = p.plus(p.times(p.c(0.4), x), p.c(op == ExprOp::acosh ? 1.5 : 0.5));
                f.push_back(p.fn(op, arg));
            }
            const std::vector<int> jac = aux_derivatives(p, f, 1);
            aux_compare("elementary functions", p, 1, jac, int(f.size()), rnd, -1.0, 1.0, 0.4);
        }
        // 5. the folding: constants, 0 and 1, integral exponents, and the errors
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
            aux_compare("folding", p, 2, {}, 0, rnd, 0.3, 1.2, 0.5);
        }
        // 6. ranges that raise: a divisor and a tan over a pole, a root of a negative range
        {
            Program p;
            const int x = p.var(0);
            p.rdivide(p.c(1.0), x), p.fn(ExprOp::tan, p.times(x, p.c(2.0))), p.rpow(x, 0.5);
            p.pow(x, -2), p.fn(ExprOp::sin, x), p.fn(ExprOp::cos, p.times(x, p.c(3.0)));
            aux_compare("raising ranges", p, 1, {}, 0, rnd, -2.0, 2.0, 1.5);
        }
    });
    return test::finish("lean expr");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
