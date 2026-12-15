// priv_check_domain - the check that an elementary function of a Taylor model is defined
//
// The expansion of f evaluates f and its derivatives at the constant term c of T and over the hull
// of c and the range of T (priv_compose). That hull must lie in the open interval (lo, hi), where
// the function and all its derivatives are finite: (0, Inf) for log and sqrt, (-1, 1) for asin
// and acos. It is called by the functions of the models, only when the checks are on.
//
// Syntax:
//           priv_check_domain(T, lo, hi, domain);
//
// Inputs:
//           T - a Taylor model
//           lo - the lower end of the domain, excluded
//           hi - the upper end of the domain, excluded
//           domain - the domain as the message writes it, any string
//
// Outputs:
//           error - Error::out_of_domain if the hull leaves (lo, hi), else nothing
//
// See also: priv_compose, log, sqrt, asin

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA raises CORA:outOfDomain in each function (log.m, sqrt.m, priv_inverse.m)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/taylm/private/priv_check_domain.h"
#include "cora/global/error.h"
#include "cora/sets/taylm/taylm.h"
#include "sets/taylm/private/priv_compose.h"

#include <array>
#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

void priv_check_domain(const Taylm &T, double lo, double hi, const std::string &domain) {
    // 1. where the expansion evaluates the function
    const std::array<double, 2> h = priv_expansion_hull(T);
    // 2. it must lie inside the domain
    if (!(h[0] > lo && h[1] < hi)) {
        CORA_FAIL(Error::out_of_domain, "the range [" + std::to_string(h[0]) + ", " +
                                            std::to_string(h[1]) +
                                            "] of the model leaves the domain " + domain);
    }
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
