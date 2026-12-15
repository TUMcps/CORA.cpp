// cosh - the hyperbolic cosine of a Taylor model
//
// The expansion of cosh(x) around the constant term c of T, sum_k f^(k)(c)/k! (T - c)^k up to the
// order N of T, plus the Lagrange remainder: the interval of f^(N+1) over the hull of c and the
// range of T, over (N+1)!, times the bounds of (T - c)^(N+1). The derivatives are sinh and cosh, so
// the remainder is bounded by the range of one of them over the hull.
//
// Syntax:
//           S = T.cosh();
//
// Inputs:
//           T - a Taylor model
//
// Outputs:
//           S - the model of cosh(T), over the variables of T, an enclosure
//
// Guarantee: outer
//
// See also: evaluate, interval, rdivide
//
// References:
//    [1] K. Makino, M. Berz. "Taylor models and other validated functional inclusion methods",
//        International Journal of Pure and Applied Mathematics, 2003.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk
// CORA: contSet/@taylm/cosh.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/sets/taylm/taylm.h"
#include "sets/taylm/private/priv_compose.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Taylm Taylm::cosh() const {
    // check inputs
    InputChecks checks;

    // 1. the series around the constant term and its Lagrange remainder
    const auto [series, rest] = priv_compose(*this, TaylorFunction::cosh);
    // 2. the remainder joins that of the series
    return series.widened(rest);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
