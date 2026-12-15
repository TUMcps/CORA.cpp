// priv_compose - the expansion of a function of one argument on a Taylor model
//
// For a function f with N + 1 derivatives on the hull H of c and the range of T (c the constant
// term of T, N its max_order), f(T) is enclosed by
//
//           f(T) = sum_{k=0}^{N} f^(k)(c)/k! (T - c)^k + f^(N+1)(H)/(N+1)! B((T - c)^(N+1)),
//
// the Lagrange form of the remainder: the coefficients f^(k)(x)/k! come from the recurrences of
// priv_taylor_coefficients, at the point c for the series and over H for the remainder, and
// B((T - c)^(N+1)) bounds the power, formed at the order 2N so that little of it is truncated. The
// powers (T - c)^k are repeated products, each truncated at N. The caller checks that H lies in
// the domain of f and its derivatives.
//
// Syntax:
//           [S, r] = priv_compose(T, f);
//           H = priv_expansion_hull(T);
//
// Inputs:
//           T - a Taylor model
//           f - the function, a TaylorFunction
//
// Outputs:
//           S - the series of f(T), over the variables of T
//           r - the Lagrange remainder [lo, hi]: S plus r encloses f(T)
//           H - the hull [lo, hi] of the constant term and the bounds of T
//
// Guarantee: outer
//
// See also: sin, exp, log, rdivide
//
// References:
//    [1] K. Makino, M. Berz. "Taylor models and other validated functional inclusion methods",
//        International Journal of Pure and Applied Mathematics, 2003.
//    [2] M. Althoff, D. Grebenyuk, N. Kochdumper. "Implementation of Taylor models in CORA 2018",
//        ARCH18.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA writes the expansion out in each function (sin.m, exp.m, log.m, ...)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/taylm/private/priv_compose.h"
#include "cora/sets/taylm/taylm.h"
#include "global/scalar_interval.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Bounds = cora::detail::ScalarInterval;

/// The constant term of T, 0 where it has none.
double aux_constant_term(const Taylm &T) {
    const auto it = T.get_coef().find(Taylm::Monomial(std::size_t(T.num_vars()), 0));
    return it == T.get_coef().end() ? 0.0 : it->second;
}

/// The series sum_k a_k T0^k with the coefficients a_k at the point c, and the last power T0^N.
std::pair<Taylm, Taylm> aux_series(const Taylm &T0, const std::vector<Bounds> &a) {
    const int n = T0.max_order();
    Taylm sum = Taylm::constant(a[0].center(), T0.num_vars(), n);
    Taylm power = Taylm::constant(1.0, T0.num_vars(), n);
    for (int k = 1; k <= n; ++k) {
        power = power.times(T0);
        sum = sum.plus(power.times(a[std::size_t(k)].center()));
    }
    return {sum, power};
}

/// The remainder a (the coefficient N + 1 over H) times the bounds of T0^(N+1), the power formed
/// from T0^N at the order 2N.
std::array<double, 2> aux_lagrange(const Taylm &T0, const Taylm &power, const Bounds &a) {
    const Taylm wide =
        Taylm::constant(1.0, T0.num_vars(), 2 * T0.max_order()).times(power).times(T0);
    const std::array<double, 2> p = wide.bounds();
    const Bounds r = cora::detail::times_zero_inf(a, {p[0], p[1]});
    return {r.lo, r.hi};
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<Taylm, std::array<double, 2>> priv_compose(const Taylm &T, TaylorFunction f) {
    // 1. the expansion point c, the constant term of T, and the hull of c and the range of T
    const double c = aux_constant_term(T);
    const std::array<double, 2> h = priv_expansion_hull(T);

    // 2. the series in T - c with the coefficients at c, and the power (T - c)^N
    const Taylm T0 = T.minus(c);
    const auto [series, power] = aux_series(T0, priv_taylor_coefficients(f, {c, c}, T.max_order()));
    // 3. the Lagrange remainder with the coefficient N + 1 over the hull
    const Bounds a = priv_taylor_coefficients(f, {h[0], h[1]}, T.max_order() + 1).back();
    // 4. the series and its remainder
    return {series, aux_lagrange(T0, power, a)};
}

std::array<double, 2> priv_expansion_hull(const Taylm &T) {
    // 1. the constant term and the bounds of the model
    const double c = aux_constant_term(T);
    const std::array<double, 2> b = T.bounds();
    // 2. their hull
    return {std::min(c, b[0]), std::max(c, b[1])};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
