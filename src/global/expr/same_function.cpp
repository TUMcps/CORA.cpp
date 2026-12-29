// same_function - whether two expressions are certainly the same function, or opposite ones
//
// Two expressions are the same function if they agree node by node, if they are polynomials whose
// difference multiplied out has no term, or if they are one operation on operands that are the same
// functions. The coefficients are rationals, so the answer true is a proof. Two ways to write one
// function that agree by another law only (sin(x)^2 + cos(x)^2 and 1) are not recognized. A
// quotient counts as a polynomial if its divisor is a number, a power up to 16; a product of more
// than 4096 pairs of terms is not multiplied out.
//
// Syntax:
//           bool res = tensor::same_function(f, g);
//           bool res = tensor::opposite_function(f, g);
//
// Inputs:
//           f - an expression of the variables
//           g - an expression of the same variables
//
// Outputs:
//           res - whether f = g, or f = -g, is proved; false proves nothing
//
// See also: isequal, exact_rational

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB compares symbolic expressions with simplify
// CORALean: ContDynamics/NonlinearSys/Operations/DynExprSameFunction.lean, DynExprTerms.lean,
// CORALean: DynExprOppositeFunction.lean, DynExprSame.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/expr/same_function.h"
#include "cora/global/expr.h"
#include "global/exact_rational.h"

#include <cmath>
#include <cstddef>
#include <map>
#include <optional>
#include <vector>

namespace cora::tensor {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Q = ExactRational;

/// A polynomial: the coefficients that are not zero, by the exponents of the variables without
/// zeros at the end.
using Terms = std::map<std::vector<int>, Q>;

/// The largest power, and the most pairs of terms, that are multiplied out.
constexpr int kPower = 16;
constexpr std::size_t kPairs = 4096;


// Polynomials -------------------------------------------------------------------------------------

/// A term added; one that becomes zero is dropped.
void aux_insert(Terms &s, const std::vector<int> &e, const Q &q) {
    const Q sum = s[e] + q;
    if (sum.is_zero()) {
        s.erase(e);
    } else {
        s[e] = sum;
    }
}

Terms aux_number(const Q &q) {
    Terms s;
    aux_insert(s, {}, q);
    return s;
}

/// a + q b.
Terms aux_sum(Terms a, const Q &q, const Terms &b) {
    for (const auto &[e, c] : b) {
        aux_insert(a, e, q * c);
    }
    return a;
}

/// The product, if it is not too long.
std::optional<Terms> aux_product(const Terms &a, const Terms &b) {
    if (a.size() * b.size() > kPairs) {
        return std::nullopt;
    }
    Terms out;
    for (const auto &[e, c] : a) {
        for (const auto &[f, d] : b) {
            std::vector<int> sum = e.size() < f.size() ? f : e;
            const std::vector<int> &less = e.size() < f.size() ? e : f;
            for (std::size_t i = 0; i < less.size(); ++i) {
                sum[i] += less[i];
            }
            aux_insert(out, sum, c * d);
        }
    }
    return out;
}

/// The power, by one factor after the other.
std::optional<Terms> aux_power(const Terms &a, int k) {
    std::optional<Terms> out = aux_number(Q(1));
    for (; k > 0 && out; --k) {
        out = aux_product(a, *out);
    }
    return out;
}

/// The terms of a sum, a difference, a product or a quotient by a number.
std::optional<Terms> aux_combined(ExprOp op, const Terms &a, const Terms &b) {
    if (op == ExprOp::mul) {
        return aux_product(a, b);
    }
    if (op == ExprOp::div) {
        const bool number = b.size() == 1 && b.begin()->first.empty();
        return number ? std::optional(aux_sum({}, Q(1) / b.begin()->second, a)) : std::nullopt;
    }
    return aux_sum(a, op == ExprOp::add ? Q(1) : Q(-1), b);
}

/// The terms of an expression, none for one that is no polynomial.
std::optional<Terms> aux_terms(const Expr &f) {
    const ExprView v = f.view();
    switch (v.op) {
    case ExprOp::constant:
        return std::isfinite(v.value) ? std::optional(aux_number(Q::from_double(v.value)))
                                      : std::nullopt;
    case ExprOp::var: {
        std::vector<int> e(std::size_t(v.index) + 1, 0);
        e.back() = 1;
        return Terms{{e, Q(1)}};
    }
    case ExprOp::add:
    case ExprOp::sub:
    case ExprOp::mul:
    case ExprOp::div: {
        // both operands first
        const std::optional<Terms> a = aux_terms(v.a), b = aux_terms(v.b);
        return a && b ? aux_combined(v.op, *a, *b) : std::nullopt;
    }
    case ExprOp::neg: {
        const std::optional<Terms> a = aux_terms(v.a);
        return a ? std::optional(aux_sum({}, Q(-1), *a)) : std::nullopt;
    }
    case ExprOp::pow: {
        // a power up to the degree that is multiplied out
        const std::optional<Terms> a =
            v.index >= 0 && v.index <= kPower ? aux_terms(v.a) : std::nullopt;
        return a ? aux_power(*a, v.index) : std::nullopt;
    }
    default:
        return std::nullopt;
    }
}

/// Whether f + sign g multiplied out has no term.
bool aux_cancel(const Expr &f, const Expr &g, int sign) {
    const std::optional<Terms> a = aux_terms(f);
    const std::optional<Terms> b = a ? aux_terms(g) : std::nullopt;
    return b && aux_sum(*a, Q(sign), *b).empty();
}


// Trees -------------------------------------------------------------------------------------------

/// Whether an operation has two operands.
bool aux_binary(ExprOp op) {
    return op == ExprOp::add || op == ExprOp::sub || op == ExprOp::mul || op == ExprOp::div;
}

/// Whether two nodes are the same leaf, or the same operation with the same exponent.
bool aux_same_node(const ExprView &a, const ExprView &b) {
    if (a.op != b.op) {
        return false;
    }
    switch (a.op) {
    case ExprOp::constant:
    case ExprOp::rpow:
        return a.value == b.value;
    case ExprOp::var:
    case ExprOp::pow:
        return a.index == b.index;
    default:
        return true;
    }
}

/// Whether two trees agree node by node.
bool aux_same_tree(const Expr &f, const Expr &g) {
    if (f.id() == g.id()) {
        return true;
    }
    const ExprView a = f.view(), b = g.view();
    if (!aux_same_node(a, b)) {
        return false;
    }
    if (a.op == ExprOp::constant || a.op == ExprOp::var) {
        return true;
    }
    return aux_same_tree(a.a, b.a) && (!aux_binary(a.op) || aux_same_tree(a.b, b.b));
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool same_function(const Expr &f, const Expr &g) {
    // 1. node by node, or as polynomials
    if (aux_same_tree(f, g) || aux_cancel(f, g, -1)) {
        return true;
    }
    // 2. their operations
    const ExprView a = f.view(), b = g.view();
    // 3. one operation with operands
    if (!aux_same_node(a, b) || a.op == ExprOp::constant || a.op == ExprOp::var) {
        return false;
    }
    // 4. each of them the same function
    return same_function(a.a, b.a) && (!aux_binary(a.op) || same_function(a.b, b.b));
}

bool opposite_function(const Expr &f, const Expr &g) {
    // 1. as polynomials
    if (aux_cancel(f, g, 1)) {
        return true;
    }
    // 2. their operations
    const ExprView a = f.view(), b = g.view();
    // 3. one is the negation of the other
    return (a.op == ExprOp::neg && same_function(a.a, g)) ||
           (b.op == ExprOp::neg && same_function(f, b.a));
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
