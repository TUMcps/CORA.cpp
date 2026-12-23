// priv_div - the quotient of two ranges
//
// See also: priv_div.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp: coracpp/expr/enclose

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"

#include <cmath>

namespace cora::tensor {

Range priv_div(const Range &a, const Range &b);

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
