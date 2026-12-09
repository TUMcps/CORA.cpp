// level_set_testing - what the tests of the level set share
//
// Syntax:
//           Expr f = test::circle(1, 1, 0.5);   Interval I = test::box({0, 0}, {2, 2});
//
// Sets:
//           the circle (x - cx)^2 + (y - cy)^2 - r^2 of two states, intervals of host numbers
//
// See also: testing.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/expr.h"
#include "testing.h"

#include <vector>

namespace test {

/// The expression (x - cx)^2 + (y - cy)^2 - r^2 of the states 0 and 1.
inline cora::tensor::Expr circle(double cx, double cy, double r) {
    const cora::tensor::Expr x = cora::tensor::Expr::var(0), y = cora::tensor::Expr::var(1);
    return cora::tensor::pow(x - cx, 2) + cora::tensor::pow(y - cy, 2) - r * r;
}

/// The interval [lo, hi] of host numbers.
inline cora::sets::Interval box(const std::vector<double> &lo, const std::vector<double> &hi) {
    return {vec(lo), vec(hi)};
}

} // namespace test

// ---------------------------------------  END OF CODE  ---------------------------------------- //
