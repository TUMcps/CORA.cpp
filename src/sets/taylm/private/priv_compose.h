// priv_compose - an elementary function of a Taylor model and its Taylor coefficients
//
// The expansion of an elementary function on a Taylor model and the Taylor coefficients of the
// function, shared by the elementary functions of Taylm.
//
// See also: priv_compose.cpp, priv_taylor_coefficients.cpp

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/taylm/taylm.h"
#include "global/scalar_interval.h"

#include <array>
#include <utility>
#include <vector>

namespace cora::sets {

/// The elementary functions that a Taylor model is expanded in.
enum class TaylorFunction {
    sin,
    cos,
    tan,
    exp,
    log,
    sqrt,
    asin,
    acos,
    atan,
    sinh,
    cosh,
    tanh,
    inverse
};

/// The series sum_k f^(k)(c)/k! (T - c)^k of f around the constant term c of T, and the
/// Lagrange remainder f^(N+1)(H)/(N+1)! B((T - c)^(N+1)) that it leaves.
std::pair<Taylm, std::array<double, 2>> priv_compose(const Taylm &T, TaylorFunction f);

/// The Taylor coefficients f^(k)(x)/k!, k = 0..n, of f over the interval X of x.
std::vector<cora::detail::ScalarInterval>
priv_taylor_coefficients(TaylorFunction f, const cora::detail::ScalarInterval &X, int n);

/// The hull of the constant term and the bounds of T: where the expansion evaluates f.
std::array<double, 2> priv_expansion_hull(const Taylm &T);


} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
