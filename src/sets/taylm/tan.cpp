// tan - the tangent of a Taylor model
//
// The expansion of tan(x) around the constant term c of T, sum_k f^(k)(c)/k! (T - c)^k up to the
// order N of T, plus the Lagrange remainder: the interval of f^(N+1) over the hull of c and the
// range of T, over (N+1)!, times the bounds of (T - c)^(N+1). The range of the model, with its
// constant term, must hold no pole pi/2 + k pi (Error::out_of_domain). CORA divides the models of
// sin and cos instead.
//
// Syntax:
//           S = T.tan();
//
// Inputs:
//           T - a Taylor model, in the domain of the function
//
// Outputs:
//           S - the model of tan(T), over the variables of T, an enclosure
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
// CORA: contSet/@taylm/tan.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/taylm/taylm.h"
#include "sets/taylm/private/priv_compose.h"

#include <array>
#include <cmath>
#include <numbers>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Taylm::tan are wrong: the expansion hull holds a pole of tan.
void aux_check_inputs(const Taylm &T) {
    const std::array<double, 2> h = priv_expansion_hull(T);
    // the first pole pi/2 + k pi at or above the lower end lies above the upper end
    const double pole =
        std::numbers::pi * (std::ceil((h[0] - std::numbers::pi / 2) / std::numbers::pi) + 0.5);
    if (!(pole > h[1])) {
        CORA_FAIL(Error::out_of_domain, "the range [" + std::to_string(h[0]) + ", " +
                                            std::to_string(h[1]) +
                                            "] of the model holds a pole of tan");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Taylm Taylm::tan() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. the series around the constant term and its Lagrange remainder
    const auto [series, rest] = priv_compose(*this, TaylorFunction::tan);
    // 2. the remainder joins that of the series
    return series.widened(rest);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
