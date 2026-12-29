// test_lean_level_set_syntax_tree - tighten_domain with inverse and hyperbolic functions
//
// One constraint with asin, acos, sinh, cosh, tanh, asinh, acosh or atanh against the oracle's
// syntaxTree.contract (SyntaxTree.contractFloat at nearest), bit for bit: each function alone, of
// a sum, a product and a power and inside the others, on random boxes over its whole domain, on one
// side of 0 and around it, at the ends of the domain, boxes without a solution, and next to every
// other operation of the tree. Where the oracle refuses a node (outside the domain or above the
// series) CORA.cpp cuts by its own pass, which has no theorem and is not compared.

// Authors:       Claude Opus 5.6, Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: specification/syntaxTree.m:asin
// ORACLE: specification/syntaxTree.m:acos
// ORACLE: specification/syntaxTree.m:sinh
// ORACLE: specification/syntaxTree.m:cosh
// ORACLE: specification/syntaxTree.m:tanh
// ORACLE: specification/syntaxTree.m:asinh
// ORACLE: specification/syntaxTree.m:acosh
// ORACLE: specification/syntaxTree.m:atanh

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/scalars.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "expr_program.h"
#include "oracle_testing.h"
#include "sets/level_set/level_set_testing.h"
#include "testing.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::tensor;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The expression as the oracle's tree.
Json aux_tree(const Expr &e) {
    const ExprView v = e.view();
    if (v.op == ExprOp::var) {
        return Json::object().set("x", v.index);
    }
    if (v.op == ExprOp::constant) {
        return Json::object().set("const", lean::wire_scalar(v.value));
    }
    Json out = Json::object(), args = Json::array();
    args.push(aux_tree(v.a));
    if (v.op == ExprOp::pow) {
        out.set("k", v.index);
    }
    if (v.op == ExprOp::add || v.op == ExprOp::sub || v.op == ExprOp::mul) {
        args.push(aux_tree(v.b));
    }
    const std::string name = v.op == ExprOp::pow    ? "power"
                             : v.op == ExprOp::rpow ? "sqrt"
                                                    : test::expr::op_name(v.op);
    return out.set("op", name).set("args", args);
}

/// How many cases the oracle answered: with a box, with none, with a bound that is NaN.
struct Count {
    int answered = 0, boxes = 0, empty = 0, undefined = 0;
};

/// tighten_domain of f = 0 on the box against the oracle.
void aux_compare(const std::string &what, const Expr &f, const std::vector<double> &lo,
                 const std::vector<double> &hi, Count &count) {
    const Interval I = test::box(lo, hi);
    std::optional<lean::Reply> r;
    try {
        r = lean::ask("syntaxTree.contract", {{"tree", lean::Wire(aux_tree(f), "")},
                                              {"B", lean::Interval(I)},
                                              {"target", lean::Interval(test::box({0}, {0}))}});
    } catch (const std::exception &refusal) {
        test::check(std::string(refusal.what()).find("refused") != std::string::npos,
                    what + ": " + refusal.what());
        return;
    }
    const std::optional<Interval> mine =
        LevelSet(f, int64_t(lo.size()), CompOp::eq).tighten_domain(I);
    ++count.answered;
    if (r->get<std::string>("status") != "ok") {
        ++count.empty;
        test::check(!mine, what + ": no solution");
        return;
    }
    // a bound that is NaN, which the oracle writes as 1.5 * 2^1024: our own pass cuts instead
    if (r->get<Json>("box").dump().find("3*2^1023") != std::string::npos) {
        ++count.undefined;
        return;
    }
    const lean::Interval box = r->get<lean::Interval>("box");
    const std::vector<double> a = box.inf().gather().data(), b = box.sup().gather().data();
    // an empty box is recognised by the oracle too: none that it returns is inverted
    for (std::size_t i = 0; i < a.size(); ++i) {
        test::check(a[i] <= b[i], what + ": inverted");
    }
    test::check(mine.has_value(), what + ": empty");
    if (mine) {
        ++count.boxes;
        oracle::check(what + ".inf", mine->inf(), box.inf());
        oracle::check(what + ".sup", mine->sup(), box.sup());
    }
}

/// A function with the part of its domain that the random boxes are drawn from.
struct Function {
    ExprOp op;
    std::string name;
    double lo, hi;
};

const std::vector<Function> &aux_functions() {
    static const std::vector<Function> all = {
        {ExprOp::asin, "asin", -1, 1},   {ExprOp::acos, "acos", -1, 1},
        {ExprOp::sinh, "sinh", -3, 3},   {ExprOp::cosh, "cosh", -3, 3},
        {ExprOp::tanh, "tanh", -3, 3},   {ExprOp::asinh, "asinh", -20, 20},
        {ExprOp::acosh, "acosh", 1, 20}, {ExprOp::atanh, "atanh", -0.99, 0.99}};
    return all;
}

/// A random subinterval of [lo, hi].
std::pair<double, double> aux_part(oracle::Random &rnd, double lo, double hi) {
    const double a = rnd.uniform(lo, hi), b = rnd.uniform(lo, hi);
    return {std::min(a, b), std::max(a, b)};
}

/// The function of a state, of a sum, a product and a power, and of the other functions.
void aux_function(const Function &fn, oracle::Random &rnd, Count &count) {
    const Expr x = Expr::var(0), y = Expr::var(1);
    const auto f = [&](const Expr &a) { return Expr::function(fn.op, a); };
    const double middle = 0.5 * (fn.lo + fn.hi), half = 0.5 * (fn.hi - fn.lo);
    for (int k = 0; k < 20; ++k) {
        const auto [a, b] = aux_part(rnd, fn.lo, fn.hi);
        const double target = rnd.uniform(-1.5, 3);
        const std::string at = fn.name + " " + std::to_string(k);
        aux_compare(at + " state", f(x) - target, {a}, {b}, count);
        aux_compare(at + " two states", f(x) - y, {a, target - 0.7}, {b, target + 0.7}, count);
        // the operand within the domain, on boxes of [-1, 1]
        const auto [c, d] = aux_part(rnd, -1, 1);
        const auto [p, q] = aux_part(rnd, -1, 1);
        const std::vector<double> lo{c, p}, hi{d, q};
        aux_compare(at + " sum", f(middle + 0.5 * half * (x + y)) - 0.5, lo, hi, count);
        aux_compare(at + " product", f(middle - half * (x * y)) - 0.7 * x, lo, hi, count);
        aux_compare(at + " square", y - f(middle + half * pow(x, 2)) * 0.3, lo, hi, count);
        aux_compare(at + " cube", -f(middle + half * pow(x, 3)) + y + 0.4, lo, hi, count);
        // inside sin, cos, atan, exp, a square root and a square, and tan and log of it
        const Expr g = f(middle + half * x);
        aux_compare(at + " sin", sin(g) - 0.5 * y, lo, hi, count);
        aux_compare(at + " cos", cos(g) - y, lo, hi, count);
        aux_compare(at + " atan, exp", atan(g) - exp(0.2 * y) + 0.6, lo, hi, count);
        aux_compare(at + " tan", tan(0.1 * g) - 0.2 * y, lo, hi, count);
        aux_compare(at + " sqrt", sqrt(pow(g, 2) + 0.1) - y, lo, hi, count);
        aux_compare(at + " log", log(cosh(g) + 0.5) - y, lo, hi, count);
        // of every other function that takes it
        for (const Function &other : aux_functions()) {
            aux_compare(at + " " + other.name, Expr::function(other.op, g) - y, lo, hi, count);
        }
    }
    // the ends of the domain, one point, no solution, past the domain
    aux_compare(fn.name + " whole", f(x) - y, {fn.lo, -5}, {fn.hi, 5}, count);
    aux_compare(fn.name + " point", f(x) - y, {middle, -5}, {middle, 5}, count);
    aux_compare(fn.name + " none", f(x) + 1000.0, {fn.lo}, {fn.hi}, count);
    aux_compare(fn.name + " below", f(x) - 0.9, {fn.lo - 1}, {fn.hi}, count);
    aux_compare(fn.name + " above", f(x) - 0.9, {fn.lo}, {fn.hi + 1000}, count);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("syntaxTree.contract", [](oracle::Random &rnd) {
        Count count;
        for (const Function &fn : aux_functions()) {
            aux_function(fn, rnd, count);
        }
        test::check(count.answered > 1500 && count.boxes > 700 && count.empty > 700 &&
                        count.undefined < 20,
                    "the oracle answered " + std::to_string(count.answered) + ", boxes " +
                        std::to_string(count.boxes) + ", empty " + std::to_string(count.empty) +
                        ", NaN " + std::to_string(count.undefined));
    });
    return test::finish("lean level set syntax tree");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
