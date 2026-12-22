// priv_sums_dense - whether a backend sums a map as its dense matrix does
//
// See also: priv_sums_dense.cpp

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: which backend sums as the reference (CORA has one backend)

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

namespace cora {

/// Whether t's backend is the reference of the oracle, whose sums run over the columns of a dense
/// matrix in ascending order: a map that sums otherwise takes its dense product there.
bool priv_sums_dense(const Tensor &t);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
