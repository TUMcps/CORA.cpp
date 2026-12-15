// priv_check_m - refuses an m of an m-sigma bound that is negative or not finite
//
// Syntax:
//           priv_check_m(m);
//
// Inputs:
//           m - the m of the m-sigma bound: finite and nonnegative (Error::wrong_value)
//
// See also: zonotope, interval, sup_norm, max_density, enclosing_probability, pyramid

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA checks m in each function, or not at all

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "sets/prob_zonotope/private/priv.h"

#include <cmath>
#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

void priv_check_m(double m) {
    // 1. the bound is finite and nonnegative
    if (!(std::isfinite(m) && m >= 0.0)) {
        CORA_FAIL(Error::wrong_value,
                  "m of the m-sigma bound must be finite and nonnegative, got " +
                      std::to_string(m));
    }
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
