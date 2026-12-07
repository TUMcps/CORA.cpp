// priv_check_domain - raises CORA's out-of-domain error for a box beyond a function's domain
//
// Syntax:
//           priv_check_domain("acos", inf, sup, -1, 1);
//
// Inputs:
//           name - the function, for the message
//           inf, sup - the bounds of the box;
//           low, high - the domain [low, high] (high may be +Inf)
//
// Outputs:
//           -   (Error::out_of_domain if some bound lies outside, as CORA's NaN check does)
//
// See also: acos, acosh

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      04-December-2026 (Tobias Ladner)

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"

#include <string>

namespace cora::sets {

void priv_check_domain(const std::string &name, const Interval &I, double low, double high);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
