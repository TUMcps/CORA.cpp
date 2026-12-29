// same_function - whether two expressions are certainly the same function, or opposite ones
//
// Two expressions are the same function if they agree node by node, or if they are the same
// multiplied out: as polynomials in the variables and in their other operations, sin(x) for
// example, which are compared the same way. The coefficients are rationals. A quotient counts as a
// polynomial if its divisor is a number, a power up to 16; where a product of more than 4096 pairs
// of terms would be multiplied out, the operands are compared instead. Two ways to write one
// function that agree by another law only (sin(x)^2 + cos(x)^2 and 1) are not recognized.
//
// Two numbers agree if they differ by at most the tolerance, absolutely or relative to the smaller
// magnitude; a term that one side does not have counts as 0. So true at a tolerance means: the two
// can be written as one expression whose numbers differ by the tolerance. At 0 they are equal.
//
// Syntax:
//           bool res = tensor::same_function(f, g, tol);
//           bool res = tensor::opposite_function(f, g, tol);
//
// Inputs:
//           f - an expression of the variables
//           g - an expression of the same variables
//           tol - the tolerance of the numbers
//
// Outputs:
//           res - whether f = g, or f = -g, is proved up to the tolerance; false proves nothing
//
// See also: isequal, exact_rational

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB compares symbolic expressions with simplify
// CORALean: ContDynamics/NonlinearSys/Operations/DynExprSameFunction.lean, DynExprTerms.lean,
// CORALean: DynExprAtoms.lean, DynExprIsAtom.lean, DynExprSame.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/expr/same_function.h"
#include "cora/global/expr.h"
#include "global/exact_rational.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <optional>
#include <utility>
#include <vector>

namespace cora::tensor {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Q = ExactRational;

/// A polynomial: the coefficients that are not zero, by the exponents of the variables without
/// zeros at the end.
using Terms = std::map<std::vector<int>, Q>;

/// The operations that are no polynomials, each a further variable of the terms.
using Atoms = std::vector<Expr>;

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


// Trees -------------------------------------------------------------------------------------------

/// Whether an operation has two operands.
bool aux_binary(ExprOp op) {
    return op == ExprOp::add || op == ExprOp::sub || op == ExprOp::mul || op == ExprOp::div;
}

/// Whether two numbers differ by at most tol, absolutely or relative to the smaller magnitude.
bool aux_near(const Q &a, const Q &b, const Q &tol) {
    const auto size = [](const Q &q) { return q.sign() < 0 ? -q : q; };
    return size(a - b) <= std::max(tol, tol * std::min(size(a), size(b)));
}

bool aux_near(double a, double b, const Q &tol) {
    return a == b || (std::isfinite(a) && std::isfinite(b) &&
                      aux_near(Q::from_double(a), Q::from_double(b), tol));
}

/// Whether two nodes are the same leaf, or the same operation with the same exponent.
bool aux_same_node(const ExprView &a, const ExprView &b, const Q &tol) {
    if (a.op != b.op) {
        return false;
    }
    switch (a.op) {
    case ExprOp::constant:
    case ExprOp::rpow:
        return aux_near(a.value, b.value, tol);
    case ExprOp::var:
    case ExprOp::pow:
        return a.index == b.index;
    default:
        return true;
    }
}

/// Whether two trees agree node by node, their numbers up to tol.
bool aux_same_tree(const Expr &f, const Expr &g, const Q &tol) {
    if (f.id() == g.id()) {
        return true;
    }
    const ExprView a = f.view(), b = g.view();
    if (!aux_same_node(a, b, tol)) {
        return false;
    }
    if (a.op == ExprOp::constant || a.op == ExprOp::var) {
        return true;
    }
    return aux_same_tree(a.a, b.a, tol) && (!aux_binary(a.op) || aux_same_tree(a.b, b.b, tol));
}


// Terms -------------------------------------------------------------------------------------------

/// The variable i.
Terms aux_variable(int i) {
    std::vector<int> e(std::size_t(i) + 1, 0);
    e.back() = 1;
    return Terms{{e, Q(1)}};
}

/// The terms of a sum, a difference or a product.
std::optional<Terms> aux_combined(ExprOp op, const Terms &a, const Terms &b) {
    if (op == ExprOp::mul) {
        return aux_product(a, b);
    }
    return aux_sum(a, op == ExprOp::add ? Q(1) : Q(-1), b);
}

/// Expressions of n variables multiplied out, the operations `atoms` as the variables after them.
struct Expansion {
    int n = 0;
    Atoms atoms;

    /// The terms; none for an operation that is not in the list and where a product is too long.
    std::optional<Terms> terms(const Expr &f) const {
        const ExprView v = f.view();
        if (is_atom(v)) {
            const auto at = std::find_if(atoms.begin(), atoms.end(),
                                         [&](const Expr &a) { return aux_same_tree(a, f, Q()); });
            return at == atoms.end() ? std::nullopt
                                     : std::optional(aux_variable(n + int(at - atoms.begin())));
        }
        switch (v.op) {
        case ExprOp::constant:
            return aux_number(Q::from_double(v.value));
        case ExprOp::var:
            return aux_variable(v.index);
        default:
            return combined(v);
        }
    }

    /// The terms of an operation that is multiplied out.
    std::optional<Terms> combined(const ExprView &v) const {
        const std::optional<Terms> a = terms(v.a);
        if (!a) {
            return std::nullopt;
        }
        // one operand, or a number as the second one
        switch (v.op) {
        case ExprOp::neg:
            return aux_sum({}, Q(-1), *a);
        case ExprOp::div:
            return aux_sum({}, Q(1) / *divisor(v.b), *a);
        case ExprOp::pow:
            return aux_power(*a, v.index);
        default: {
            const std::optional<Terms> b = terms(v.b);
            return b ? aux_combined(v.op, *a, *b) : std::nullopt;
        }
        }
    }

    /// The number that an expression is, multiplied out without other operations; none for 0.
    static std::optional<Q> divisor(const Expr &f) {
        const std::optional<Terms> b = Expansion().terms(f);
        return b && b->size() == 1 && b->begin()->first.empty() ? std::optional(b->begin()->second)
                                                                : std::nullopt;
    }

    /// Whether an expression is an operation that is not multiplied out.
    static bool is_atom(const ExprView &v) {
        switch (v.op) {
        case ExprOp::constant:
            return !std::isfinite(v.value);
        case ExprOp::var:
        case ExprOp::add:
        case ExprOp::sub:
        case ExprOp::mul:
        case ExprOp::neg:
            return false;
        case ExprOp::div:
            return !divisor(v.b);
        case ExprOp::pow:
            return v.index < 0 || v.index > kPower;
        default:
            return true;
        }
    }
};

/// Adds the operations of an expression that are not multiplied out, each once.
void aux_collect(const Expr &f, Atoms &atoms) {
    const ExprView v = f.view();
    if (Expansion::is_atom(v)) {
        if (std::none_of(atoms.begin(), atoms.end(),
                         [&](const Expr &a) { return aux_same_tree(a, f, Q()); })) {
            atoms.push_back(f);
        }
        return;
    }
    if (v.op == ExprOp::constant || v.op == ExprOp::var) {
        return;
    }
    aux_collect(v.a, atoms);
    // the divisor is a number
    if (aux_binary(v.op) && v.op != ExprOp::div) {
        aux_collect(v.b, atoms);
    }
}

/// Whether every coefficient agrees, a missing one 0.
bool aux_close(const Terms &a, const Terms &b, const Q &tol) {
    const auto at = [](const Terms &s, const std::vector<int> &e) {
        const auto found = s.find(e);
        return found == s.end() ? Q() : found->second;
    };
    return std::all_of(a.begin(), a.end(),
                       [&](const auto &t) { return aux_near(t.second, at(b, t.first), tol); }) &&
           std::all_of(b.begin(), b.end(),
                       [&](const auto &t) { return aux_near(at(a, t.first), t.second, tol); });
}


// Functions ---------------------------------------------------------------------------------------

/// The number of variables that the tree reads, at least `count`.
int aux_variables(const Expr &f, int count) {
    const ExprView v = f.view();
    if (v.op == ExprOp::var) {
        return std::max(count, v.index + 1);
    }
    if (v.op == ExprOp::constant) {
        return count;
    }
    count = aux_variables(v.a, count);
    return aux_binary(v.op) ? aux_variables(v.b, count) : count;
}

/// The operations of f and of g that are not multiplied out, at one place those that are the same
/// function; one that the other side does not have stands on both.
std::pair<Atoms, Atoms> aux_matched(const Expr &f, const Expr &g, const Q &tol) {
    Atoms mine, other;
    aux_collect(f, mine);
    aux_collect(g, other);
    Atoms partner = mine;
    std::vector<bool> used(mine.size(), false);
    for (const Expr &b : other) {
        std::size_t i = 0;
        while (i < mine.size() && (used[i] || !same_function(mine[i], b, tol))) {
            ++i;
        }
        if (i < mine.size()) {
            used[i] = true;
            partner[i] = b;
        } else {
            mine.push_back(b);
            partner.push_back(b);
            used.push_back(true);
        }
    }
    return {mine, partner};
}

/// Whether both are one operation on operands that are the same functions.
bool aux_same_operands(const ExprView &a, const ExprView &b, const Q &tol) {
    return aux_same_node(a, b, tol) && a.op != ExprOp::constant && a.op != ExprOp::var &&
           same_function(a.a, b.a, tol) && (!aux_binary(a.op) || same_function(a.b, b.b, tol));
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool same_function(const Expr &f, const Expr &g, const ExactRational &tol) {
    // 1. node by node
    if (aux_same_tree(f, g, tol)) {
        return true;
    }
    // 2. their operations
    const ExprView a = f.view(), b = g.view();
    // 3. none of them is multiplied out
    if (Expansion::is_atom(a) && Expansion::is_atom(b)) {
        return aux_same_operands(a, b, tol);
    }
    // 4. the terms, the other operations in them matched
    const int n = aux_variables(g, aux_variables(f, 0));
    const auto [mine, other] = aux_matched(f, g, tol);
    const std::optional<Terms> s = Expansion{n, mine}.terms(f), t = Expansion{n, other}.terms(g);
    // 5. term by term, or operand by operand where a product is too long
    return s && t ? aux_close(*s, *t, tol) : aux_same_operands(a, b, tol);
}

bool same_function(const Expr &f, const Expr &g, double tol) {
    // 1. the tolerance as the number that it is
    return same_function(f, g, Q::from_double(tol));
}

bool opposite_function(const Expr &f, const Expr &g, double tol) {
    // 1. f against -g
    return same_function(f, -g, tol);
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
