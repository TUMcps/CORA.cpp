// priv_separates - whether a direction proves two zonotopes apart
//
// With the generators [G1 G2 tol I], the distance y'(c2 - c1) rounded down has to exceed the sum of
// the |y'g| rounded up, every sum from the first index to the last, in directed rounding. Whoever
// proposed y, true is a proof and false refutes nothing. A NaN, an infinity or an overflow anywhere
// proves nothing.
//
// Syntax:
//           bool apart = priv_separates(Z1, Z2, tol, y);
//
// Inputs:
//           Z1 - a zonotope on the host
//           Z2 - a zonotope of the same dimension on the host
//           tol - how far Z2 is enlarged in every coordinate
//           y - the direction from Z1 towards Z2
//
// Outputs:
//           apart - whether y proves that no point of Z1 is within tol of a point of Z2 in every
//             coordinate; false for y of another length
//
// See also: Zonotope::is_intersecting

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA takes its solver's answer
// CORALean: ContSet/Zonotope/Float/Operations/Separates.lean, bit for bit at binary64, which has no
// CORALean: overflow (there its verdict can be true and this one false)
// CORA.cpp: coracpp/zonotope/separates

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/directed_rounding.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// reach plus |y'g| rounded up, for the generator g (n values, `stride` apart): the farther end of
/// the product rounded both ways; NaN if an end is NaN.
double aux_add_reach(double reach, const std::vector<double> &y, const double *g,
                     std::size_t stride) {
    using cora::detail::add_down, cora::detail::add_up;
    using cora::detail::mul_down, cora::detail::mul_up;
    double lo = 0, hi = 0;
    for (std::size_t i = 0; i < y.size(); ++i) {
        lo = add_down(lo, mul_down(y[i], g[i * stride]));
        hi = add_up(hi, mul_up(y[i], g[i * stride]));
    }
    if (std::isnan(lo) || std::isnan(hi)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return add_up(reach, std::max(-lo, hi));
}

/// How far the sum of the sets reaches along y: the generators of Z1, of Z2, then of tol.
double aux_reach(const HostZonotope &Z1, const HostZonotope &Z2, double tol,
                 const std::vector<double> &y) {
    double reach = 0;
    for (const HostZonotope *Z : {&Z1, &Z2}) {
        for (std::size_t j = 0; j < std::size_t(Z->m); ++j) {
            reach = aux_add_reach(reach, y, Z->G.data() + j, std::size_t(Z->m));
        }
    }
    std::vector<double> axis(y.size(), 0.0);
    for (std::size_t k = 0; k < y.size(); ++k) {
        axis[k] = tol;
        reach = aux_add_reach(reach, y, axis.data(), 1);
        axis[k] = 0.0;
    }
    return reach;
}

/// y'(c2 - c1) rounded down, each difference by its end that gives the smaller product.
double aux_distance(const std::vector<double> &c1, const std::vector<double> &c2,
                    const std::vector<double> &y) {
    using cora::detail::add_down, cora::detail::mul_down;
    using cora::detail::sub_down, cora::detail::sub_up;
    double distance = 0;
    for (std::size_t i = 0; i < y.size(); ++i) {
        distance = add_down(distance, std::min(mul_down(y[i], sub_down(c2[i], c1[i])),
                                               mul_down(y[i], sub_up(c2[i], c1[i]))));
    }
    return distance;
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool priv_separates(const HostZonotope &Z1, const HostZonotope &Z2, double tol,
                    const std::vector<double> &y) {
    // 1. a direction of the dimension
    if (y.size() != std::size_t(Z1.n)) {
        return false;
    }
    // 2. how far the sum of the sets reaches along y
    const double reach = aux_reach(Z1, Z2, tol, y);
    // 3. the distance of the centers along y
    const double distance = aux_distance(Z1.c, Z2.c, y);
    // 4. strictly farther; NaN proves nothing
    return reach < distance;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
