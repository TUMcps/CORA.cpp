// priv_diag - a helper of the functions of PolyLevelSet that several files share
//
// See also: priv_diag.cpp

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/poly_level_set/poly_level_set.h"

namespace cora::sets {

/// The coefficient blocks A1 (m1, q1) and A2 (m2, q2) on the diagonal, +0 elsewhere.
Tensor priv_diag(const Tensor &A1, const Tensor &A2);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
