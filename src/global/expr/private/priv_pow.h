// priv_pow - the range of an integer power
//
// See also: priv_pow.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      08-December-2026 (Tobias Ladner)

// CORA.cpp: coracpp/expr/enclose

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"

#include <cmath>

namespace cora::tensor {

Range priv_pow(const Range &a, int n);

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
