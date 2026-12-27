// priv_affine - the coefficients and the variables of an expression
//
// An expression is affine as written if it is a sum of variables times numbers and a number; a
// number may be any term without variables. x*y - x*y is not affine as written.
//
// Syntax:
//           affine = priv_affine(e);
//           same = priv_same(e, f);
//           variables = priv_variables(e);
//
// Inputs:
//           e - an expression
//           f - an expression
//
// Outputs:
//           affine - the nonzero coefficients per variable and the constant; none if not affine
//           same - whether e and f are written the same
//           variables - the variables that occur in e
//
// See also: priv_formalize

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: converter/spaceex2cora/phase1/step5/eq2linSys.m
// CORA: converter/spaceex2cora/phase1/step5/eq2linSysFlat.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "dynamics/spaceex/private/priv.h"

#include <cmath>
#include <iterator>
#include <optional>
#include <set>
#include <string>
#include <utility>

using cora::tensor::Expr;
using cora::tensor::ExprOp;
using cora::tensor::ExprView;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Parts of a term ---------------------------------------------------------------------------------

/// Whether the operation has two operands.
bool aux_binary(ExprOp op) {
    return op == ExprOp::add || op == ExprOp::sub || op == ExprOp::mul || op == ExprOp::div;
}

/// Adds the variables of e to `out`.
void aux_collect(const Expr &e, std::set<int> &out) {
    const ExprView v = e.view();
    if (v.op == ExprOp::var) {
        out.insert(v.index);
    } else if (v.op != ExprOp::constant) {
        aux_collect(v.a, out);
        if (aux_binary(v.op)) {
            aux_collect(v.b, out);
        }
    }
}

/// The function of one operand at a number.
std::optional<double> aux_function(ExprOp op, double x) {
    static const std::pair<ExprOp, double (*)(double)> known[] = {
        {ExprOp::sin, std::sin},     {ExprOp::cos, std::cos},    {ExprOp::tan, std::tan},
        {ExprOp::exp, std::exp},     {ExprOp::log, std::log},    {ExprOp::asin, std::asin},
        {ExprOp::acos, std::acos},   {ExprOp::atan, std::atan},  {ExprOp::sinh, std::sinh},
        {ExprOp::cosh, std::cosh},   {ExprOp::tanh, std::tanh},  {ExprOp::asinh, std::asinh},
        {ExprOp::acosh, std::acosh}, {ExprOp::atanh, std::atanh}};
    for (const auto &[f, apply] : known) {
        if (f == op) {
            return apply(x);
        }
    }
    return std::nullopt;
}

/// The value of an expression without variables; none if it has some.
std::optional<double> aux_number(const Expr &e) {
    const ExprView v = e.view();
    if (v.op == ExprOp::constant) {
        return v.value;
    }
    if (v.op == ExprOp::var) {
        return std::nullopt;
    }
    const std::optional<double> a = aux_number(v.a);
    if (!a) {
        return std::nullopt;
    }
    // two operands, a sign, a power, else a function
    if (aux_binary(v.op)) {
        const std::optional<double> b = aux_number(v.b);
        if (!b) {
            return std::nullopt;
        }
        return v.op == ExprOp::add   ? *a + *b
               : v.op == ExprOp::sub ? *a - *b
               : v.op == ExprOp::mul ? *a * *b
                                     : *a / *b;
    }
    if (v.op == ExprOp::neg) {
        return -*a;
    }
    if (v.op == ExprOp::pow || v.op == ExprOp::rpow) {
        return std::pow(*a, v.op == ExprOp::pow ? double(v.index) : v.value);
    }
    return aux_function(v.op, *a);
}


// Sums --------------------------------------------------------------------------------------------

/// Adds scale * e to `out`; false if e is not affine.
bool aux_add(const Expr &e, double scale, Affine &out) {
    const ExprView v = e.view();
    switch (v.op) {
    case ExprOp::var:
        out.a[v.index] += scale;
        return true;
    case ExprOp::add:
    case ExprOp::sub:
        return aux_add(v.a, scale, out) && aux_add(v.b, v.op == ExprOp::add ? scale : -scale, out);
    case ExprOp::neg:
        return aux_add(v.a, -scale, out);
    // a product or a quotient with a number, else a number as a whole
    case ExprOp::mul:
        if (const std::optional<double> a = aux_number(v.a)) {
            return aux_add(v.b, scale * *a, out);
        }
        if (const std::optional<double> b = aux_number(v.b)) {
            return aux_add(v.a, scale * *b, out);
        }
        return false;
    case ExprOp::div:
        if (const std::optional<double> b = aux_number(v.b)) {
            return aux_add(v.a, scale / *b, out);
        }
        return false;
    default:
        if (const std::optional<double> x = aux_number(e)) {
            out.c += scale * *x;
            return true;
        }
        return false;
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::optional<Affine> priv_affine(const Expr &e) {
    // 1. the coefficients of the sum, if there are some
    Affine out;
    const bool affine = aux_add(e, 1.0, out);
    // 2. a variable that cancels is none
    for (auto term = out.a.begin(); term != out.a.end();) {
        term = term->second == 0.0 ? out.a.erase(term) : std::next(term);
    }
    // 3. none if the term is not affine
    return affine ? std::optional<Affine>(out) : std::nullopt;
}

bool priv_same(const Expr &a, const Expr &b) {
    // 1. the texts of both, a variable apart from a number
    const auto name = [](int i) { return std::string("v").append(std::to_string(i)); };
    return a.to_string(name) == b.to_string(name);
}

std::set<int> priv_variables(const Expr &e) {
    // 1. the variables of the tree
    std::set<int> out;
    aux_collect(e, out);
    return out;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
