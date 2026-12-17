// convert2set - the set of the states that satisfy a predicate
//
// A predicate (a comparison, or & of comparisons) holds at the states of a set: the polytope
// {x | A x <= b} of its rows when all comparisons are linear, else the level set {x | f_i(x) ~_i 0}
// of its sides. A comparison e1 op e2 is the row or constraint e1 - e2 <= 0 (< for a level set)
// for op < and <=, and e2 - e1 <= 0 for > and >=. Variable x_i is coordinate i (0-based), so the
// set has the dimension of the largest variable index plus one. A strict comparison becomes a
// closed row of the polytope. Anything but a predicate is Error::not_supported.
//
// Syntax:
//           S = phi.convert2set();
//
// Inputs:
//           phi - a predicate: a comparison, or & of comparisons
//
// Outputs:
//           S - the Polytope or LevelSet of the states that satisfy it (closed for a linear strict
//             comparison)
//
// Guarantee: outer
//
// See also: is_predicate, is_linear_predicate, atomic_proposition.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Benedikt Seidl
// CORA: specification/@stl/convert2set.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/specification/stl.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The comparisons of a conjunction, in order.
void aux_cube(const Stl &phi, std::vector<Stl> &comps) {
    if (phi.kind() == StlKind::comparison) {
        comps.push_back(phi);
        return;
    }
    aux_cube(phi.lhs(), comps);
    aux_cube(phi.rhs(), comps);
}

/// The largest variable index of an expression, -1 for none.
int64_t aux_top(const StlExpr &e) {
    switch (e.kind()) {
    case StlExprKind::variable:
        return e.index();
    case StlExprKind::number:
        return -1;
    case StlExprKind::pow:
    case StlExprKind::fun:
        return aux_top(e.left());
    default:
        return std::max(aux_top(e.left()), aux_top(e.right()));
    }
}

/// The dimension of the set: the largest variable index of the comparisons plus one, at least 1.
int64_t aux_dimension(const std::vector<Stl> &comps) {
    int64_t top = 0;
    for (const Stl &comp : comps) {
        top = std::max({top, aux_top(comp.expr_lhs()) + 1, aux_top(comp.expr_rhs()) + 1});
    }
    return std::max<int64_t>(top, 1);
}


// Linear Comparisons ------------------------------------------------------------------------------

/// The coefficients c and the offset d of a linear expression c x + d over n coordinates.
std::pair<std::vector<double>, double> aux_affine(const StlExpr &e, int64_t n) {
    std::vector<double> c(static_cast<std::size_t>(n), 0.0);
    if (e.kind() == StlExprKind::number) {
        return {c, e.value()};
    }
    if (e.kind() == StlExprKind::variable) {
        c[static_cast<std::size_t>(e.index())] = 1.0;
        return {c, 0.0};
    }
    // a product of a linear expression and a number scales it
    if (e.kind() == StlExprKind::mul) {
        const bool left_number = e.left().kind() == StlExprKind::number;
        const double a = left_number ? e.left().value() : e.right().value();
        auto [ci, d] = aux_affine(left_number ? e.right() : e.left(), n);
        std::transform(ci.begin(), ci.end(), ci.begin(), [a](double v) { return a * v; });
        return {ci, a * d};
    }
    // a sum or a difference of two linear expressions
    const auto [c1, d1] = aux_affine(e.left(), n);
    const auto [c2, d2] = aux_affine(e.right(), n);
    const double s = e.kind() == StlExprKind::add ? 1.0 : -1.0;
    for (std::size_t i = 0; i < c.size(); ++i) {
        c[i] = c1[i] + s * c2[i];
    }
    return {c, d1 + s * d2};
}

/// The elementary function of that name of an expression of the states.
tensor::Expr aux_function(const std::string &name, const tensor::Expr &a) {
    using E = tensor::Expr;
    using F = E (*)(const E &);
    static const std::map<std::string, F> kFunctions = {
        {"sin", [](const E &x) { return tensor::sin(x); }},
        {"cos", [](const E &x) { return tensor::cos(x); }},
        {"tan", [](const E &x) { return tensor::tan(x); }},
        {"exp", [](const E &x) { return tensor::exp(x); }},
        {"sqrt", [](const E &x) { return tensor::sqrt(x); }},
        {"log", [](const E &x) { return tensor::log(x); }},
        {"asin", [](const E &x) { return tensor::asin(x); }},
        {"acos", [](const E &x) { return tensor::acos(x); }},
        {"atan", [](const E &x) { return tensor::atan(x); }},
        {"sinh", [](const E &x) { return tensor::sinh(x); }},
        {"cosh", [](const E &x) { return tensor::cosh(x); }},
        {"tanh", [](const E &x) { return tensor::tanh(x); }},
    };
    return kFunctions.at(name)(a);
}

/// The expression of the states that the formula's expression denotes.
tensor::Expr aux_expr(const StlExpr &e) {
    switch (e.kind()) {
    case StlExprKind::variable:
        return tensor::Expr::var(static_cast<int>(e.index()));
    case StlExprKind::number:
        return {e.value()};
    case StlExprKind::add:
        return aux_expr(e.left()) + aux_expr(e.right());
    case StlExprKind::sub:
        return aux_expr(e.left()) - aux_expr(e.right());
    case StlExprKind::mul:
        return aux_expr(e.left()) * aux_expr(e.right());
    case StlExprKind::pow:
        return tensor::pow(aux_expr(e.left()), static_cast<int>(e.exponent()));
    case StlExprKind::fun:
        return aux_function(e.name(), aux_expr(e.left()));
    }
    CORA_FAIL(Error::report_to_dev, "unknown expression kind");
}

/// Whether the comparison holds where e1 - e2 is small (< and <=).
bool aux_below(const Stl &comp) { return comp.cmp() == StlCmp::lt || comp.cmp() == StlCmp::le; }

/// The polytope of linear comparisons: one row per comparison.
CORA_FROM_NUMBERS Polytope aux_polytope(const std::vector<Stl> &comps, int64_t n) {
    std::vector<double> A, b;
    for (const Stl &comp : comps) {
        // e1 - e2 <= 0, flipped for > and >=
        const auto [c1, d1] = aux_affine(comp.expr_lhs(), n);
        const auto [c2, d2] = aux_affine(comp.expr_rhs(), n);
        const double s = aux_below(comp) ? 1.0 : -1.0;
        for (std::size_t i = 0; i < c1.size(); ++i) {
            A.push_back(s * (c1[i] - c2[i]));
        }
        b.push_back(s * (d2 - d1));
    }
    const auto m = static_cast<int64_t>(comps.size());
    return {Tensor::from_data(A, {m, n}), Tensor::from_data(b, {m})};
}

/// The level set of comparisons: one constraint per comparison.
LevelSet aux_level_set(const std::vector<Stl> &comps, int64_t n) {
    std::vector<tensor::Expr> eqs;
    std::vector<CompOp> ops;
    for (const Stl &comp : comps) {
        // e1 - e2 below 0, flipped for > and >=
        const tensor::Expr diff = aux_expr(comp.expr_lhs()) - aux_expr(comp.expr_rhs());
        eqs.push_back(aux_below(comp) ? diff : -diff);
        const bool strict = comp.cmp() == StlCmp::lt || comp.cmp() == StlCmp::gt;
        ops.push_back(strict ? CompOp::lt : CompOp::le);
    }
    return {eqs, n, ops};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the formula is no predicate.
void aux_check_inputs(const Stl &phi) {
    if (!(phi.is_predicate())) {
        CORA_FAIL(Error::not_supported,
                  "only a comparison or a conjunction of comparisons is a set, got " +
                      phi.to_string());
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Set Stl::convert2set() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. the comparisons of the conjunction
    std::vector<Stl> comps;
    aux_cube(*this, comps);
    // 2. the dimension: the largest variable index plus one
    const int64_t n = aux_dimension(comps);
    // 3. the rows of a polytope if all comparisons are linear
    if (is_linear_predicate()) {
        return aux_polytope(comps, n);
    }
    // 4. constraints of a level set otherwise
    return aux_level_set(comps, n);
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
