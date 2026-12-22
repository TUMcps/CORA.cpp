// priv_entries_finite - whether no entry of the tensors is NaN or infinite
//
// The entries of a CPU tensor are read in place, without an allocation. On another device it is one
// sum per tensor and one read of their total; only a total that is not finite looks at the entries,
// as large finite ones can overflow in it. No gradient is recorded.
//
// Syntax:
//           bool ok = priv_entries_finite(tensors);
//
// Inputs:
//           tensors - the tensors, each of any shape (...); undefined ones are skipped
//
// Outputs:
//           ok - whether every entry is finite
//
// See also: priv_check_finite.h

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA calls isfinite on arrays in the memory of the CPU

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <span>

namespace cora {

/// Whether every entry of the tensors is finite.
bool priv_entries_finite(std::span<const Tensor> tensors);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
