// priv_directed_enclosure - the values of expressions at a point between two doubles, proven
//
// Interval arithmetic over the trees with directed rounding (global/directed_rounding.h): sums,
// products, quotients, integer powers, square roots by Newton steps from above, sine and cosine by
// 40 halvings of the argument and as many doublings, tangent as their quotient, arctangent by
// bisection. The other operations (exp, log, the hyperbolic functions, asin, acos, a real power)
// have no certified enclosure in doubles.
//
// Syntax:
//           std::optional<std::vector<ScalarInterval>> r = priv_directed_enclosure(exprs, z);
//
// Inputs:
//           exprs - the expressions
//           z - the point, one number per variable
//
// Outputs:
//           r - an interval around the exact value of each expression, NaN where an operation is
//             not certified to be defined at the point; empty with an operation without an
//             enclosure
//
// See also: priv_linearize_distance, priv_sampled_distance

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA has no directed rounding
// CORALean: ContDynamics/NonlinearSys/Operations/DynExprEncloseFloat.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "global/scalar_interval.h"

#include <optional>
#include <vector>

namespace cora::dynamics {

/// The halvings of the angles, the Newton steps of the roots and the steps of the bisections.
constexpr int kDirectedPrecision = 40;

/// The enclosures of the values at z; empty if an operation has none.
std::optional<std::vector<cora::detail::ScalarInterval>>
priv_directed_enclosure(const std::vector<tensor::Expr> &exprs, const std::vector<double> &z);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
