// same_function - whether two expressions are certainly the same function, or opposite ones
//
// See also: same_function.cpp

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"

namespace cora::tensor {

/// Whether f and g are proved to be the same function: by their trees, or multiplied out.
bool same_function(const Expr &f, const Expr &g);

/// Whether f and -g are proved to be the same function.
bool opposite_function(const Expr &f, const Expr &g);

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
