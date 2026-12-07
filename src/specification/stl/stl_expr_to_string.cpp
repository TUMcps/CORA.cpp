// stl_expr_to_string - the to_string of StlExpr
//
// Syntax:
//           res = S.stl_expr_to_string();
//
// Inputs:
//           -
//
// Outputs:
//           res - a std::string
//
// See also: stl

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Stl, split from stl.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/specification/stl.h"

#include "specification/stl/private/priv_node.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>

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

/// A power: a sum, difference or product as base is bracketed.
std::string aux_power(const StlExpr &e) {
    const StlExprKind b = e.left().kind();
    const bool bracket = b == StlExprKind::add || b == StlExprKind::sub || b == StlExprKind::mul;
    return (bracket ? "(" + e.left().to_string() + ")" : e.left().to_string()) + "^" +
           std::to_string(e.exponent());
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
        return left().to_string() + " - " + right().to_string();
    case StlExprKind::mul:
        return left().to_string() + "*" + right().to_string();
    case StlExprKind::pow:
        return aux_power(*this);
    }
    // 2. no such kind
    CORA_FAIL(Error::report_to_dev, "to_string: an unknown expression kind");
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
