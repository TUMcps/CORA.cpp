// priv_check_nan - raises the out-of-domain error for a result with a NaN bound
//
// Error::out_of_domain if a bound of the result is NaN.
//
// Syntax:
//           priv_check_nan("power", lo, hi, "base >= 0");
//
// Inputs:
//           name - the operation, for the message
//           lo - the lower bounds of the result
//           hi - the upper bounds of the result
//           domain - the valid domain, for the message
//
// See also: priv_check_domain

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <string>

namespace cora::sets {

void priv_check_nan(const std::string &name, const Tensor &lo, const Tensor &hi,
                    const std::string &domain);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
