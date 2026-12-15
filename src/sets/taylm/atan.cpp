// atan - the arctangent of a Taylor model
//
// The expansion of atan(x) around the constant term c of T, sum_k f^(k)(c)/k! (T - c)^k up to the
// order N of T, plus the Lagrange remainder: the interval of f^(N+1) over the hull of c and the
// range of T, over (N+1)!, times the bounds of (T - c)^(N+1). CORA expands atan around 0 after the
// argument transform (T - c)/(1 + c T) instead.
//
// Syntax:
//           S = T.atan();
//
// Inputs:
//           T - a Taylor model
//
// Outputs:
//           S - the model of atan(T), over the variables of T, an enclosure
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
// CORA: contSet/@taylm/atan.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/sets/taylm/taylm.h"
#include "sets/taylm/private/priv_compose.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Taylm Taylm::atan() const {
    // check inputs
    InputChecks checks;

    // 1. the series around the constant term and its Lagrange remainder
    const auto [series, rest] = priv_compose(*this, TaylorFunction::atan);
    // 2. the remainder joins that of the series
    return series.widened(rest);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
