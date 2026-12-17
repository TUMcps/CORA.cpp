// stl_expr_to_string - the text of an expression
//
// Variables by name, numbers as MATLAB's num2str writes them (integers plainly, else at least five
// significant digits), sums and differences as "a + b" and "a - b", products as "a*b" and powers as
// "a^k". A sum or difference is bracketed as the operand of a product, as the right operand of a
// difference and as the base of a power, a product as the base of a power, and a negative number as
// the right operand of a difference or product, so that the text reads as the expression is built
// ("x1 - (x2 - x3)", "(x2 + x3)*x1"). MATLAB CORA writes none of these brackets.
//
// Syntax:
//           text = e.to_string();
//           std::cout << e;
//
// Inputs:
//           e - an expression
//
// Outputs:
//           text - the expression as text, e.g. "x1 + 2*x2"
//
// See also: stl.h, to_string

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Stl, split from stl.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/specification/stl.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// MATLAB's num2str of a scalar: integers plainly, else at least 5 significant digits.
std::string aux_num2str(double x) {
    if (std::isnan(x)) {
        return "NaN";
    }
    if (std::isinf(x)) {
        return x < 0 ? "-Inf" : "Inf";
    }
    char buf[64];
    if (x == std::floor(x) && std::fabs(x) < 1e15) {
        std::snprintf(buf, sizeof buf, "%.0f", x == 0 ? 0.0 : x);
        return buf;
    }
    const int digits =
        std::min(16, std::max(static_cast<int>(std::floor(std::log10(std::fabs(x)))) + 5, 5));
    std::snprintf(buf, sizeof buf, "%.*g", digits, x);
    return buf;
}

/// The text of an operand, in brackets if `bracket` holds.
std::string aux_operand(const StlExpr &e, bool bracket) {
    return bracket ? "(" + e.to_string() + ")" : e.to_string();
}

/// Whether the expression is a sum or a difference.
bool aux_is_sum(const StlExpr &e) {
    return e.kind() == StlExprKind::add || e.kind() == StlExprKind::sub;
}

/// Whether the expression is a negative number, written with its sign.
bool aux_is_negative(const StlExpr &e) {
    return e.kind() == StlExprKind::number && std::signbit(e.value());
}

/// A power: a sum, difference or product as base is bracketed.
std::string aux_power(const StlExpr &e) {
    return aux_operand(e.left(), aux_is_sum(e.left()) || e.left().kind() == StlExprKind::mul) +
           "^" + std::to_string(e.exponent());
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::string StlExpr::to_string() const {
    // 1. written by kind
    switch (kind()) {
    case StlExprKind::variable:
        return name();
    case StlExprKind::number:
        return aux_num2str(value());
    case StlExprKind::add:
        return left().to_string() + " + " + right().to_string();
    case StlExprKind::sub:
        return left().to_string() + " - " +
               aux_operand(right(), aux_is_sum(right()) || aux_is_negative(right()));
    case StlExprKind::mul:
        return aux_operand(left(), aux_is_sum(left())) + "*" +
               aux_operand(right(), aux_is_sum(right()) || aux_is_negative(right()));
    case StlExprKind::pow:
        return aux_power(*this);
    case StlExprKind::fun:
        return name() + "(" + left().to_string() + ")";
    }
    // 2. no such kind
    CORA_FAIL(Error::report_to_dev, "an unknown expression kind");
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
