// priv_per_channel - parameters of one entry or one per channel, spread over the values
//
// The element-wise affine and the batch norm layer take each parameter as one entry for all values
// or one entry per group (a channel); priv_expand repeats the entry of each group over its values.
//
// Syntax:
//           ok = priv_fits(p, groups);
//           v = priv_expand(p, groups, per);
//
// Inputs:
//           p - the parameter (1) or (groups)
//           groups - the number of groups
//           per - the number of consecutive values of a group
//
// Outputs:
//           ok - whether p has one entry or one per group
//           v - one entry per value (groups * per)
//
// See also: elementwise_affine.cpp, batch_norm.cpp

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the shared step of two layers' constructors

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <cstdint>

namespace cora::nn {

/// Whether p has one entry or one per group.
bool priv_fits(const Tensor &p, int64_t groups);

/// The values p (one entry or one per group of `per` consecutive values) as one entry per value.
Tensor priv_expand(const Tensor &p, int64_t groups, int64_t per);

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
