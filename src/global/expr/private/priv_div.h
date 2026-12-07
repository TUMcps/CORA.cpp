// priv_div - a helper of the functions of Expr that several files share
//
// See also: priv_div.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"

#include <cmath>

namespace cora::tensor {

Range priv_div(const Range &a, const Range &b);

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
