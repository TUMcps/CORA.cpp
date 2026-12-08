// priv_check_domain - raises the out-of-domain error for an interval beyond a function's domain
//
// Error::out_of_domain if a bound of a nonempty member lies outside the domain; a NaN bound
// is outside.
//
// Syntax:
//           priv_check_domain("acos", I, -1, 1);
//
// Inputs:
//           name - the function, for the message
//           I - an interval (its empty members are not checked)
//           low - the lower end of the domain [low, high]
//           high - the upper end of the domain (may be +Inf)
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
