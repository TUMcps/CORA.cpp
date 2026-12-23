// priv_sqrt - the range of the square root
//
// See also: priv_sqrt.cpp

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp: coracpp/expr/enclose

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"

namespace cora::tensor {

/// The range of sqrt over a: a.lo / sqrt(a.lo) below (0 where sqrt(a.lo) is not above 0).
Range priv_sqrt(const Range &a);

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
