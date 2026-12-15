// asin - the arcsine of a Taylor model
//
// The expansion of asin(x) around the constant term c of T, sum_k f^(k)(c)/k! (T - c)^k up to the
// order N of T, plus the Lagrange remainder: the interval of f^(N+1) over the hull of c and the
// range of T, over (N+1)!, times the bounds of (T - c)^(N+1). The range of the model, with its
// constant term, must lie in (-1, 1) (Error::out_of_domain). The remainder is the Lagrange form of
// the (N+1)-th derivative, a sound enclosure (docs/cora-differences.md).
//
// Syntax:
//           S = T.asin();
//
// Inputs:
//           T - a Taylor model, in the domain of the function
//
// Outputs:
//           S - the model of asin(T), over the variables of T, an enclosure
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
// CORA: contSet/@taylm/asin.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/sets/taylm/taylm.h"
#include "sets/taylm/private/priv_check_domain.h"
#include "sets/taylm/private/priv_compose.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Taylm::asin are wrong.
void aux_check_inputs(const Taylm &T) { priv_check_domain(T, -1.0, 1.0, "(-1, 1) of asin"); }

} // namespace


// ===========================================  MAIN  =========================================== //

Taylm Taylm::asin() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. the series around the constant term and its Lagrange remainder
    const auto [series, rest] = priv_compose(*this, TaylorFunction::asin);
    // 2. the remainder joins that of the series
    return series.widened(rest);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
