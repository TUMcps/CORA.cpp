// sqrt - the square root of a Taylor model
//
// The expansion of sqrt(x) around the constant term c of T, sum_k f^(k)(c)/k! (T - c)^k up to the
// order N of T, plus the Lagrange remainder: the interval of f^(N+1) over the hull of c and the
// range of T, over (N+1)!, times the bounds of (T - c)^(N+1). The range of the model, with its
// constant term, must be positive (Error::out_of_domain): at 0 the derivatives have no bound.
//
// Syntax:
//           S = T.sqrt();
//
// Inputs:
//           T - a Taylor model, in the domain of the function
//
// Outputs:
//           S - the model of sqrt(T), over the variables of T, an enclosure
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
// CORA: contSet/@taylm/sqrt.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/sets/taylm/taylm.h"
#include "sets/taylm/private/priv_check_domain.h"
#include "sets/taylm/private/priv_compose.h"

#include <limits>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Taylm::sqrt are wrong.
void aux_check_inputs(const Taylm &T) {
    priv_check_domain(T, 0.0, std::numeric_limits<double>::infinity(), "(0, Inf) of sqrt");
}

} // namespace


// ===========================================  MAIN  =========================================== //

Taylm Taylm::sqrt() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. the series around the constant term and its Lagrange remainder
    const auto [series, rest] = priv_compose(*this, TaylorFunction::sqrt);
    // 2. the remainder joins that of the series
    return series.widened(rest);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
